from __future__ import annotations
from pathlib import Path
import collections,gc,hashlib,json,os,sys,time,traceback
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
os.environ["WANDB_MODE"]="disabled"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"

WORK=Path(__file__).resolve().parent
ROOT=Path(r"C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer")
RUN=ROOT/"outputs/training_smoke/local_001"
CKPT=RUN/"checkpoint"
RESULT=WORK/"synthetic_smoke_resume_results.json"
r={"scope":"Fresh independent process, existing local synthetic checkpoint; exactly one additional diagnostic optimizer step, no hardware/network/download/upload.","pid":os.getpid(),"ok":False,"original_artifacts_read_only":True}
def phase(s):print(json.dumps({"phase":s}),flush=True)
def tensor_hash(t):
    x=t.detach().cpu().contiguous()
    return hashlib.sha256(x.view(__import__("torch").uint8).numpy().tobytes()).hexdigest()
def dtype_counts(named):
    c=collections.Counter()
    for n,p in named:c[str(p.dtype)]+=p.numel()
    return dict(c)
start=time.perf_counter()
try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_model,load_file
    from huggingface_hub import try_to_load_from_cache
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline,policy_action_to_transition,transition_to_policy_action
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    original=json.loads((RUN/"report.json").read_text())
    cfg=PreTrainedConfig.from_pretrained(CKPT);cfg.device="cuda";cfg.push_to_hub=False
    r["environment"]={"torch":torch.__version__,"gpu":torch.cuda.get_device_name(0),"bf16_supported":torch.cuda.is_bf16_supported(),"HF_HUB_OFFLINE":os.environ["HF_HUB_OFFLINE"]}
    r["config"]={"state_shape":list(cfg.input_features["observation.state"].shape),"action_shape":list(cfg.output_features["action"].shape),"max_state_dim":cfg.max_state_dim,"max_action_dim":cfg.max_action_dim,"image_keys":list(cfg.image_features),"cfg_optimizer_lr":cfg.optimizer_lr,"cfg_optimizer_betas":list(cfg.optimizer_betas),"cfg_optimizer_weight_decay":cfg.optimizer_weight_decay}
    assert r["config"]["state_shape"]==[12] and r["config"]["action_shape"]==[12]
    phase("construct local policy")
    policy=SmolVLAPolicy.from_pretrained(CKPT,config=cfg)
    trainable=[(n,p) for n,p in policy.named_parameters() if p.requires_grad]
    frozen=[(n,p) for n,p in policy.named_parameters() if not p.requires_grad]
    r["trainable"]={"tensor_count":len(trainable),"numel":sum(p.numel() for n,p in trainable),"default_reload_dtype_numel":dtype_counts(trainable),"frozen_dtype_numel":dtype_counts(frozen)}
    with safe_open(CKPT/"model.safetensors",framework="pt",device="cpu") as sf:
        disk_keys=set(sf.keys());state=policy.state_dict()
        r["weight_keys"]={"disk_count":len(disk_keys),"model_state_count":len(state),"disk_only":sorted(disk_keys-set(state)),"model_only":sorted(set(state)-disk_keys)}
        assert disk_keys==set(state)
        default_mismatch=[]
        for n,p in trainable:
            saved=sf.get_tensor(n)
            if p.dtype!=saved.dtype or not torch.equal(p.detach().cpu(),saved):default_mismatch.append(n)
        r["trainable"]["default_reload_mismatch_tensor_count"]=len(default_mismatch)
        r["trainable"]["default_reload_mismatch_examples"]=default_mismatch[:8]
    # Restore intended training dtype BEFORE strict checkpoint reload; optimizer constructed afterwards.
    for n,p in trainable:p.data=p.data.float()
    missing,unexpected=load_model(policy,str(CKPT/"model.safetensors"),strict=True,device="cuda")
    r["weight_keys"].update(strict_missing=sorted(missing),strict_unexpected=sorted(unexpected))
    assert not missing and not unexpected
    with safe_open(CKPT/"model.safetensors",framework="pt",device="cpu") as sf:
        bad=[]
        for n,t in policy.state_dict().items():
            saved=sf.get_tensor(n)
            if t.dtype!=saved.dtype or not torch.equal(t.detach().cpu(),saved):bad.append(n)
    assert not bad,bad[:5]
    r["weight_keys"]["all_tensors_exact_after_explicit_restore"]=True
    r["trainable"]["restored_dtype_numel"]=dtype_counts(trainable)
    assert all(p.dtype==torch.float32 for n,p in trainable)
    assert r["trainable"]["numel"]==original["trainable_params"]
    phase("inspect source checkpoint delta")
    base=try_to_load_from_cache("lerobot/smolvla_base","model.safetensors",revision=original["model_revision"])
    assert isinstance(base,str) and Path(base).is_file()
    train_names={n for n,p in trainable};frozen_names={n for n,p in frozen}
    changed_train=[];changed_frozen=[]
    with safe_open(base,framework="pt",device="cpu") as src,safe_open(CKPT/"model.safetensors",framework="pt",device="cpu") as dst:
        assert set(src.keys())==set(dst.keys())
        for n in src.keys():
            a=src.get_tensor(n);b=dst.get_tensor(n)
            assert a.shape==b.shape
            if not torch.equal(a.to(b.dtype),b):
                (changed_frozen if n in frozen_names else changed_train).append(n)
        tracked_name=original["changed_parameter"]
        source_delta=float((dst.get_tensor(tracked_name)-src.get_tensor(tracked_name).float()).abs().max())
    r["source_comparison"]={"cached_source":base,"same_key_set_and_shapes":True,"changed_trainable_tensor_count":len(changed_train),"changed_frozen_tensor_count":len(changed_frozen),"changed_frozen_names":changed_frozen,"tracked_head_delta_vs_source":source_delta,"reported_tracked_delta":original["max_parameter_delta"]}
    assert not changed_frozen
    assert abs(source_delta-original["max_parameter_delta"])<=1e-10
    phase("restore optimizer and scaler")
    saved_opt=torch.load(RUN/"optimizer.pt",map_location="cpu",weights_only=True)
    optimizer=torch.optim.AdamW([p for n,p in trainable],lr=1e-5,weight_decay=0)
    optimizer.load_state_dict(saved_opt["optimizer"])
    current_opt=optimizer.state_dict()
    assert len(current_opt["param_groups"])==len(saved_opt["optimizer"]["param_groups"])==1
    assert len(current_opt["param_groups"][0]["params"])==len(trainable)
    same=True;tensor_comparisons=0
    for sid,vals in saved_opt["optimizer"]["state"].items():
        for key,value in vals.items():
            actual=current_opt["state"][sid][key]
            if torch.is_tensor(value):
                tensor_comparisons+=1
                if actual.dtype!=value.dtype or not torch.equal(actual.detach().cpu(),value):same=False
            elif actual!=value:same=False
    assert same
    shape_bad=[]
    for (_,p),sid in zip(trainable,current_opt["param_groups"][0]["params"]):
        for key in ["exp_avg","exp_avg_sq"]:
            if sid in current_opt["state"] and current_opt["state"][sid][key].shape!=p.shape:shape_bad.append([sid,key])
    assert not shape_bad
    steps_before={sid:float(v["step"]) for sid,v in current_opt["state"].items()}
    assert saved_opt["step"]==5 and all(v==5 for v in steps_before.values())
    group={k:v for k,v in current_opt["param_groups"][0].items() if k!="params"}
    r["optimizer"]={"saved_global_step":saved_opt["step"],"state_entries":len(steps_before),"parameter_count":len(trainable),"moment_shapes_match":True,"all_saved_state_tensors_restored_exact":same,"state_tensor_comparisons":tensor_comparisons,"steps_before":sorted(set(steps_before.values())),"param_group":group,"saved_param_names_present":"param_names" in group,"parameter_order_sha256":hashlib.sha256(json.dumps([(n,list(p.shape)) for n,p in trainable]).encode()).hexdigest()}
    amp_dtype=torch.bfloat16 if original["amp_dtype"]=="torch.bfloat16" else torch.float16
    scaler=torch.amp.GradScaler("cuda",enabled=amp_dtype==torch.float16)
    scaler.load_state_dict(saved_opt["scaler"])
    r["scaler"]={"amp_dtype":str(amp_dtype),"enabled":scaler.is_enabled(),"saved_state":saved_opt["scaler"],"restored_state":scaler.state_dict(),"scope":"BF16 uses a disabled scaler; empty state is expected, not evidence of FP16 dynamic-scale recovery."}
    assert scaler.state_dict()==saved_opt["scaler"]
    cpu_rng=saved_opt["torch_rng"].clone();cuda_rng=[x.clone() for x in saved_opt["cuda_rng"]]
    del saved_opt,current_opt
    gc.collect()
    phase("load processors and reconstruct synthetic input")
    pre=PolicyProcessorPipeline.from_pretrained(CKPT,config_filename="policy_preprocessor.json")
    post=PolicyProcessorPipeline.from_pretrained(CKPT,config_filename="policy_postprocessor.json",to_transition=policy_action_to_transition,to_output=transition_to_policy_action)
    mean=torch.linspace(1200,2800,12);std=torch.linspace(180,360,12)
    pre_stats=next(s for s in pre.steps if type(s).__name__=="NormalizerProcessorStep")._tensor_stats
    post_stats=next(s for s in post.steps if type(s).__name__=="UnnormalizerProcessorStep")._tensor_stats
    stats_ok=True
    for stats in [pre_stats,post_stats]:
        assert set(stats)=={"observation.state","action"}
        for key in stats:
            for field,ref in [("mean",mean),("std",std)]:
                actual=stats[key][field].detach().cpu()
                assert list(actual.shape)==[12]
                stats_ok=stats_ok and torch.equal(actual,ref)
    assert stats_ok
    g=torch.Generator().manual_seed(2026)
    eps=torch.randn(1,50,12,generator=g)
    raw={"observation.state":mean[None]+.2*std[None],"action":mean[None,None]+eps*std[None,None]*.2,"action_is_pad":torch.zeros(1,50,dtype=torch.bool),"task":["synthetic pipeline diagnostic; do not deploy"]}
    for key in cfg.image_features:raw[key]=torch.rand(1,3,256,256,generator=g)
    ng=torch.Generator(device="cuda").manual_seed(20261128)
    noise=torch.randn(1,50,32,device="cuda",generator=ng)
    tim=torch.full((1,),.5,device="cuda")
    torch.save({"raw":raw,"noise":noise.cpu(),"time":tim.cpu(),"scope":"reviewer reconstructed CPU batch; NEW separately seeded noise, not original saved batch"},WORK/"synthetic_smoke_reviewer_inputs.pt")
    expected_action=(raw["action"]-mean)/std
    batch=pre(raw)
    state_diff=float((batch["observation.state"].cpu()-.2).abs().max())
    action_diff=float((batch["action"].cpu()-expected_action).abs().max())
    back=post(batch["action"].clone())
    raw_action=mean[None,None]+eps*std[None,None]*.2
    roundtrip=float((back.cpu()-raw_action).abs().max())
    r["processor"]={"keys":sorted(pre_stats),"statistics_match_declared_linspace_exact":stats_ok,"state_shape":list(batch["observation.state"].shape),"action_shape":list(batch["action"].shape),"state_max_abs_diff_vs_point2":state_diff,"action_max_abs_diff_vs_manual":action_diff,"action_roundtrip_max_abs_diff":roundtrip}
    assert list(batch["observation.state"].shape)==[1,12] and list(batch["action"].shape)==[1,50,12]
    assert state_diff<=1e-5 and action_diff<=1e-5 and roundtrip<=1e-3
    r["input_reconstruction"]={"cpu_generator_seed":2026,"cpu_generation_order":["action noise shape [1,50,12]"]+list(cfg.image_features),"new_noise_generator":"dedicated CUDA generator, seed 20261128","time_value":.5,"original_raw_batch_saved":False,"original_noise_saved":False,"claim":"Reconstructed CPU batch under same Torch/version and image-key order; no saved original batch hash to prove identity. New noise is deliberate; NOT exact uninterrupted step 6.","reviewer_inputs":"synthetic_smoke_reviewer_inputs.pt","raw_state_hash":tensor_hash(raw["observation.state"]),"raw_action_hash":tensor_hash(raw_action),"new_noise_hash":tensor_hash(noise)}
    phase("restore RNG and execute one diagnostic step")
    policy.train()
    torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(cuda_rng)
    r["rng"]={"cpu_state_restored_exact":torch.equal(torch.get_rng_state(),cpu_rng),"cuda_states_restored_exact":all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),cuda_rng)),"cuda_state_count":len(cuda_rng)}
    assert r["rng"]["cpu_state_restored_exact"] and r["rng"]["cuda_states_restored_exact"]
    tracked=dict(policy.named_parameters())[tracked_name];before=tracked.detach().cpu().clone()
    torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=amp_dtype):loss,loss_info=policy(batch,noise=noise,time=tim)
    assert bool(torch.isfinite(loss))
    scaler.scale(loss).backward();scaler.unscale_(optimizer)
    grad=torch.nn.utils.clip_grad_norm_([p for n,p in trainable],10,error_if_nonfinite=True)
    scaler.step(optimizer);scaler.update()
    torch.cuda.synchronize()
    post_state=optimizer.state_dict()
    steps_after={sid:float(v["step"]) for sid,v in post_state["state"].items()}
    incremented=sum(steps_after[sid]==step+1 for sid,step in steps_before.items())
    assert incremented>0
    assert all(steps_after[sid] in [step,step+1] for sid,step in steps_before.items())
    delta=float((tracked.detach().cpu()-before).abs().max());assert delta>0
    frozen_bad=[]
    with safe_open(CKPT/"model.safetensors",framework="pt",device="cpu") as sf:
        for n,p in frozen:
            if not torch.equal(p.detach().cpu(),sf.get_tensor(n)):frozen_bad.append(n)
    assert not frozen_bad
    r["next_step"]={"loss":float(loss.detach()),"grad_norm_before_clip":float(grad),"head_max_abs_update":delta,"optimizer_steps_after":sorted(set(steps_after.values())),"incremented_state_entries":incremented,"frozen_tensor_count_checked":len(frozen),"changed_frozen_tensors":frozen_bad,"seconds":time.perf_counter()-t,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20}
    policy.eval()
    with torch.no_grad(),torch.autocast("cuda",dtype=amp_dtype):prediction=policy.predict_action_chunk(batch,noise=noise)
    r["next_step"]["prediction_shape"]=list(prediction.shape);r["next_step"]["prediction_finite"]=bool(torch.isfinite(prediction).all())
    assert list(prediction.shape)==[1,50,12] and r["next_step"]["prediction_finite"]
    r["ok"]=True
except Exception:
    r["error"]=traceback.format_exc()
finally:
    r["seconds_total"]=time.perf_counter()-start
    RESULT.write_text(json.dumps(r,indent=2,default=str,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(r,indent=2,default=str,allow_nan=False),flush=True)
sys.exit(0 if r["ok"] else 1)

