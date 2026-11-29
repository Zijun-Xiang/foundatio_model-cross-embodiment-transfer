"""Five-step SmolVLA optimizer check with SYNTHETIC 12-D data.

Not robot learning evidence. Does not access devices, Drive, wandb or the Hub
for uploads. Public checkpoint download only. Results are labelled diagnostic.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.setdefault('WANDB_MODE','disabled')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=5)
    args=p.parse_args()
    if not 1<=args.steps<=20: raise ValueError('Diagnostic restricted to 1..20 steps')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    report={'scope':'SYNTHETIC optimizer smoke test, NOT NexArm task training or transfer evidence',
        'hardware_connected':False,'real_dataset':False,'steps_requested':args.steps,'ok':False}
    try:
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_model
        from lerobot.configs import PreTrainedConfig
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required for this bounded diagnostic')
        torch.manual_seed(2026)
        revision='5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
        path=snapshot_download('lerobot/smolvla_base',revision=revision,allow_patterns=['*.json','*.safetensors'])
        cfg=PreTrainedConfig.from_pretrained(path)
        cfg.device='cuda'; cfg.push_to_hub=False
        cfg.input_features['observation.state']=PolicyFeature(type=FeatureType.STATE,shape=(12,))
        cfg.output_features['action']=PolicyFeature(type=FeatureType.ACTION,shape=(12,))
        policy=SmolVLAPolicy.from_pretrained(path,config=cfg)
        missing,unexpected=load_model(policy,str(Path(path)/'model.safetensors'),strict=False,device='cuda')
        if missing or unexpected: raise RuntimeError(f'Unexpected load keys: {missing}, {unexpected}')
        policy.train()
        trainable=[(n,p) for n,p in policy.named_parameters() if p.requires_grad]
        for _,param in trainable: param.data=param.data.float()
        optimizer=torch.optim.AdamW([p for _,p in trainable],lr=1e-5,weight_decay=0)
        amp_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler=torch.amp.GradScaler('cuda',enabled=amp_dtype==torch.float16)
        mean=torch.linspace(1200,2800,12); std=torch.linspace(180,360,12)
        stats={k:{'mean':mean,'std':std} for k in ['observation.state','action']}
        pre,post=make_smolvla_pre_post_processors(cfg,dataset_stats=stats)
        g=torch.Generator().manual_seed(2026)
        raw={'observation.state':mean[None]+.2*std[None],
            'action':mean[None,None]+torch.randn(1,50,12,generator=g)*std[None,None]*.2,
            'action_is_pad':torch.zeros(1,50,dtype=torch.bool),
            'task':['synthetic pipeline diagnostic; do not deploy']}
        for k in cfg.image_features: raw[k]=torch.rand(1,3,256,256,generator=g)
        batch=pre(raw)
        assert batch['observation.state'].shape==(1,12)
        assert torch.allclose(batch['observation.state'],torch.full((1,12),.2,device='cuda'),atol=1e-5)
        noise=torch.randn(1,50,32,device='cuda'); tim=torch.full((1,),.5,device='cuda')
        tracked_name,tracked=next((n,p) for n,p in trainable if 'action_out_proj.weight' in n)
        before=tracked.detach().cpu().clone()
        frozen_name,frozen=next((n,p) for n,p in policy.named_parameters() if not p.requires_grad)
        frozen_before=frozen.detach().cpu().clone()
        logs=[]; start=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=amp_dtype): loss,_=policy(batch,noise=noise,time=tim)
            if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            grad=torch.nn.utils.clip_grad_norm_([p for _,p in trainable],10,error_if_nonfinite=True)
            scaler.step(optimizer); scaler.update()
            entry={'step':step+1,'loss':float(loss.detach()),'grad_norm_before_clip':float(grad)}
            logs.append(entry); print(json.dumps(entry),flush=True)
        delta=float((tracked.detach().cpu()-before).abs().max())
        if not delta>0: raise RuntimeError('tracked action head did not update')
        if not torch.equal(frozen.detach().cpu(),frozen_before): raise RuntimeError('frozen parameter changed')
        ckpt=out/'checkpoint'; policy.save_pretrained(ckpt); pre.save_pretrained(ckpt); post.save_pretrained(ckpt)
        torch.save({'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),'step':args.steps,
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},out/'optimizer.pt')
        # Check that written model tensors match every current tensor exactly.
        from safetensors.torch import load_file
        saved=load_file(str(ckpt/'model.safetensors'))
        current=policy.state_dict()
        for n,v in saved.items():
            if not torch.equal(v,current[n].detach().cpu()): raise RuntimeError(f'save mismatch: {n}')
        report.update(ok=True,model_revision=revision,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
            amp_dtype=str(amp_dtype),trainable_params=sum(p.numel() for _,p in trainable),
            input_state_dim=12,action_dim=12,logged_steps=logs,seconds=time.perf_counter()-start,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
            changed_parameter=tracked_name,max_parameter_delta=delta,frozen_parameter_checked=frozen_name,
            saved_tensor_count=len(saved),saved_tensors_exact=True,
            limitations=['synthetic statistics/images/actions','no task success metric','no raw encoder to radian mapping',
                'optimizer state saved; full fresh-process resume not yet tested','no evaluation on robot or simulation'])
    except Exception:
        report['error']=traceback.format_exc()
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report['ok'] else 1

if __name__=='__main__': raise SystemExit(main())
