"""Fresh-process FP32-before-strict-load restoration; three saved fixed-noise forwards, no new optimizer steps."""
import collections, gc, hashlib, json, os, pathlib, sys, time, traceback
for k,v in {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','WANDB_MODE':'disabled','PYTHONDONTWRITEBYTECODE':'1'}.items():os.environ[k]=v
W=pathlib.Path(__file__).resolve().parent; S=W/'public_demo_001_snapshot'
sys.path.insert(0,str(S/'vendor/lerobot-nexarm/src'))
R=S/'outputs/public_demo_smoke/so100_002'; CK=R/'checkpoint'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def phase(s):print(json.dumps({'phase':s}),flush=True)
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
r={'scope':__doc__,'pid':os.getpid(),'ok':False,'original_artifacts_read_only':True}; start=time.perf_counter()
try:
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_model
    from huggingface_hub import try_to_load_from_cache
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    import lerobot.policies.smolvla.modeling_smolvla as impl
    from lerobot.processor import PolicyProcessorPipeline,policy_action_to_transition,transition_to_policy_action
    assert pathlib.Path(impl.__file__).resolve()==(S/'vendor/lerobot-nexarm/src/lerobot/policies/smolvla/modeling_smolvla.py').resolve()
    original=read(R/'report.json'); ds=read(W/'public_demo_001_data_results.json'); stat=read(R/'train_statistics.json')
    assert ds['ok'] and torch.cuda.is_available()
    r['environment']={'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'modeling_module':impl.__file__,
        'modeling_sha256':sha(impl.__file__),'HF_HUB_OFFLINE':os.environ['HF_HUB_OFFLINE']}
    phase('construct cached model, promote trainable tensors before any trained-checkpoint load')
    cfg=PreTrainedConfig.from_pretrained(CK);cfg.device='cuda';cfg.push_to_hub=False
    assert cfg.input_features['observation.state'].shape==(6,) and cfg.output_features['action'].shape==(6,)
    assert cfg.chunk_size==50 and cfg.max_action_dim==32 and cfg.empty_cameras==0
    policy=SmolVLAPolicy(cfg).to('cuda')
    default_dtypes={n:p.dtype for n,p in policy.state_dict().items()}
    trainable=[(n,p) for n,p in policy.named_parameters() if p.requires_grad]
    frozen=[(n,p) for n,p in policy.named_parameters() if not p.requires_grad]
    r['default_trainable_dtypes']=dict(collections.Counter(str(p.dtype) for _,p in trainable))
    for _,p in trainable:p.data=p.data.float()
    missing,unexpected=load_model(policy,str(CK/'model.safetensors'),strict=True,device='cuda')
    assert not missing and not unexpected
    with safe_open(CK/'model.safetensors',framework='pt',device='cpu') as sf:
        state=policy.state_dict();assert set(sf.keys())==set(state)
        bad=[]
        for n,t in state.items():
            a=sf.get_tensor(n)
            if a.dtype!=t.dtype or not torch.equal(a,t.detach().cpu()):bad.append(n)
        assert not bad,bad[:5]
    r['weights']={'disk_count':len(state),'model_count':len(state),'strict_missing':sorted(missing),'strict_unexpected':sorted(unexpected),
        'all_dtypes_and_values_exact':True,'trainable_tensors':len(trainable),'trainable_numel':sum(p.numel() for _,p in trainable),
        'trainable_dtypes':dict(collections.Counter(str(p.dtype) for _,p in trainable)),'frozen_tensors':len(frozen)}
    assert len(state)==500 and len(trainable)==155 and all(p.dtype==torch.float32 for _,p in trainable)
    phase('compare trained artifact to pinned cached source with initialization dtype accounted for')
    base=try_to_load_from_cache('lerobot/smolvla_base','model.safetensors',revision=original['model_revision'])
    assert isinstance(base,str) and pathlib.Path(base).is_file()
    train_names={n for n,p in trainable}; frozen_names={n for n,p in frozen}; changed_train=[]; changed_frozen=[]; changed_other=[]
    with safe_open(base,framework='pt',device='cpu') as a,safe_open(CK/'model.safetensors',framework='pt',device='cpu') as b:
        assert set(a.keys())==set(b.keys())
        for n in a.keys():
            av=a.get_tensor(n);bv=b.get_tensor(n);assert av.shape==bv.shape
            init=av.to(default_dtypes[n]).to(bv.dtype)
            if not torch.equal(init,bv):
                (changed_train if n in train_names else changed_frozen if n in frozen_names else changed_other).append(n)
    assert len(changed_train)==155 and not changed_frozen and not changed_other
    r['source_comparison']={'path':base,'sha256':sha(base),'revision':original['model_revision'],
        'changed_trainable':len(changed_train),'changed_frozen':changed_frozen,'changed_other_state':changed_other,
        'comparison_rule':'cast original weights to constructor dtype, then saved dtype; matches initial strict base load followed by FP32 trainable promotion'}
    phase('restore optimizer20, parameter order, scaler and RNG')
    saved=torch.load(R/'optimizer.pt',map_location='cpu',weights_only=True)
    assert saved['step']==20
    assert saved['optimizer']['param_groups'][0]['param_names']==[n for n,p in trainable]
    optimizer=torch.optim.AdamW([p for n,p in trainable],lr=1e-5,weight_decay=0)
    optimizer.load_state_dict(saved['optimizer']); current=optimizer.state_dict()
    assert current['param_groups']==saved['optimizer']['param_groups']
    compared=0; steps=[]
    for sid, vals in saved['optimizer']['state'].items():
        for k,v in vals.items():
            q=current['state'][sid][k]
            if torch.is_tensor(v):assert q.dtype==v.dtype and torch.equal(q.detach().cpu(),v);compared+=1
            else:assert q==v
        steps.append(float(current['state'][sid]['step']))
    assert len(steps)==155 and set(steps)=={20.}
    for (_,p),sid in zip(trainable,current['param_groups'][0]['params']):
        for k in ['exp_avg','exp_avg_sq']:
            t=current['state'][sid][k]; assert t.shape==p.shape and t.dtype==torch.float32 and torch.isfinite(t).all()
    amp=torch.bfloat16 if original['amp_dtype']=='torch.bfloat16' else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=amp==torch.float16);scaler.load_state_dict(saved['scaler'])
    assert scaler.state_dict()==saved['scaler']
    torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
    assert torch.equal(torch.get_rng_state(),saved['torch_rng']) and all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),saved['cuda_rng']))
    r['optimizer']={'step':20,'state_entries':len(steps),'state_tensors_compared':compared,'all_values_dtypes_exact':True,
        'param_names_order_exact':True,'state_shapes_match_parameters':True,'step_values':sorted(set(steps)),
        'loaded_lr':optimizer.param_groups[0]['lr'],'loaded_betas':list(optimizer.param_groups[0]['betas']),
        'loaded_weight_decay':optimizer.param_groups[0]['weight_decay'],'cfg_default_lr':cfg.optimizer_lr,
        'note':'actual saved optimizer settings restored; cfg defaults are not the effective training optimizer'}
    r['scaler']={'enabled':scaler.is_enabled(),'saved_state':saved['scaler'],'restored_exact':True,'note':'BF16 disabled scaler, not FP16 dynamic-scaling evidence'}
    r['rng']={'CPU_exact':True,'CUDA_exact':True,'CUDA_state_count':len(saved['cuda_rng'])}
    del saved,current;gc.collect()
    phase('load saved processors and reconstruct real RGB/action inputs independently')
    pre=PolicyProcessorPipeline.from_pretrained(CK,config_filename='policy_preprocessor.json')
    post=PolicyProcessorPipeline.from_pretrained(CK,config_filename='policy_postprocessor.json',to_transition=policy_action_to_transition,to_output=transition_to_policy_action)
    pre_st=next(x for x in pre.steps if type(x).__name__=='NormalizerProcessorStep')._tensor_stats
    post_st=next(x for x in post.steps if type(x).__name__=='UnnormalizerProcessorStep')._tensor_stats
    for stats in [pre_st,post_st]:
        assert set(stats)=={'observation.state','action'}
        for k in stats:
            for f in ['mean','std']:
                v=stats[k][f].detach().cpu(); ref=torch.tensor(stat[k][f],dtype=torch.float32)
                assert v.shape==(6,) and torch.equal(v,ref)
    inputs=np.load(W/'public_demo_001_replay_inputs.npz');batches=[]; checks=[]
    for i in range(3):
        raw={'observation.state':torch.from_numpy(inputs[f'state_{i}'].copy()),'action':torch.from_numpy(inputs[f'action_{i}'].copy()),
             'action_is_pad':torch.zeros(1,50,dtype=torch.bool),'task':[ds['replay_inputs']['task']]}
        state=raw['observation.state'].clone();action=raw['action'].clone()
        for cam,key in [('top','camera1'),('wrist','camera2')]:
            raw['observation.images.'+key]=torch.from_numpy(inputs[f'{cam}_{i}'].copy()).permute(2,0,1).float()[None]/255
        batch=pre(raw)
        assert batch['action'].shape==(1,50,6) and batch['observation.state'].shape==(1,6)
        diffs={}
        for k,original_raw in [('observation.state',state),('action',action)]:
            mean=torch.tensor(stat[k]['mean'],dtype=torch.float32);std=torch.tensor(stat[k]['std'],dtype=torch.float32)
            expected=(original_raw-mean)/(std+1e-8)
            diffs[k]=float((batch[k].detach().cpu()-expected).abs().max()); assert diffs[k]<=1e-6
        inverse=post(batch['action'].clone()).detach().cpu();rt=float((inverse-action).abs().max());assert rt<=1e-4
        checks.append({'state_shape':list(batch['observation.state'].shape),'action_shape':list(batch['action'].shape),'normalization_max_abs_diff':diffs,'action_inverse_max_abs_diff':rt})
        batches.append(batch)
    r['processors']={'stats_keys':sorted(pre_st),'all_stats_exact_float32_from_train922':True,'input_checks':checks}
    # Cached tokenizer files are observed and hashed; no network resolution or added download.
    r['cached_tokenizer_files']={}
    for file in ['tokenizer.json','tokenizer_config.json','special_tokens_map.json']:
        cached=try_to_load_from_cache(cfg.vlm_model_name,file)
        if isinstance(cached,str) and pathlib.Path(cached).is_file():r['cached_tokenizer_files'][file]={'path':cached,'sha256':sha(cached)}
    phase('replay three stored fixed-noise evaluations; no optimizer step')
    fixed=torch.load(R/'fixed_evaluation_noise.pt',map_location='cpu',weights_only=True)
    assert len(fixed['noise'])==len(fixed['time'])==3
    policy.eval();values=[];torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(),torch.autocast('cuda',dtype=amp):
        for batch,noise,t in zip(batches,fixed['noise'],fixed['time']):
            assert noise.shape==(1,50,32) and torch.isfinite(noise).all()
            loss,_=policy(batch,noise=noise.to('cuda'),time=t.to('cuda'))
            assert torch.isfinite(loss);values.append(float(loss))
    diffs=[abs(a-b) for a,b in zip(values,original['evaluation_fixed_noise_after'])]
    r['fixed_evaluation']={'fresh_process_values':values,'recorded_after_values':original['evaluation_fixed_noise_after'],'abs_diffs':diffs,'tolerance':1e-6,
        'match':max(diffs)<=1e-6,'same_saved_noise_and_time':True,'optimizer_steps_executed_by_reviewer':0}
    assert max(diffs)<=1e-6,diffs
    r['peak_allocated_MiB']=torch.cuda.max_memory_allocated()/2**20
    r['ok']=True
except Exception:r['error']=traceback.format_exc()
finally:
    r['elapsed_s']=time.perf_counter()-start
    (W/'public_demo_001_restore_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(r,indent=2,allow_nan=False),flush=True)
sys.exit(0 if r['ok'] else 1)
