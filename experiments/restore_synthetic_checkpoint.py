"""Faithful restore entry for this project's synthetic diagnostic checkpoints.

Restores model/AdamW/processors/scaler/RNG. Does not train or access devices.
It does not promise an identical next update without the original saved batch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['WANDB_MODE']='disabled'


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def restore(run_dir):
    import torch
    from safetensors.torch import load_file, load_model
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline, policy_action_to_transition, transition_to_policy_action
    run_dir=Path(run_dir).resolve()
    checkpoint=run_dir/'checkpoint'
    original=json.loads((run_dir/'report.json').read_text())
    if original.get('ok') is not True or 'SYNTHETIC' not in original.get('scope',''):
        raise ValueError('This entry only accepts successful synthetic diagnostic reports')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required by the saved processor')
    cfg=PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device='cuda'; cfg.push_to_hub=False
    policy=SmolVLAPolicy.from_pretrained(checkpoint,config=cfg)
    trainable=[(n,p) for n,p in policy.named_parameters() if p.requires_grad]
    saved=load_file(str(checkpoint/'model.safetensors'))
    if set(saved)!=set(policy.state_dict()): raise ValueError('Saved/model tensor keys differ')
    # Converting already-rounded values to float is insufficient. Restore the
    # destination dtype FIRST, then read the original bytes again with strict=True.
    for n,param in policy.named_parameters(): param.data=param.data.to(dtype=saved[n].dtype)
    for n,buffer in policy.named_buffers():
        # Nonpersistent rotary buffers are reconstructed from configuration and
        # deliberately absent from state_dict / safetensors.
        if n in saved: buffer.data=buffer.data.to(dtype=saved[n].dtype)
    if any(p.dtype!=torch.float32 for _,p in trainable):
        raise ValueError('This diagnostic expects FP32 optimizer parameters')
    load_model(policy,str(checkpoint/'model.safetensors'),strict=True,device='cuda')
    current=policy.state_dict()
    for name,tensor in saved.items():
        actual=current[name].detach().cpu()
        if actual.dtype!=tensor.dtype or not torch.equal(actual,tensor):
            raise ValueError(f'Weight restoration mismatch: {name}')
    tensor_count=len(saved)
    del saved,current
    state=torch.load(run_dir/'optimizer.pt',map_location='cpu',weights_only=True)
    optimizer=torch.optim.AdamW([p for _,p in trainable],lr=1e-5,weight_decay=0)
    optimizer.load_state_dict(state['optimizer'])
    loaded=optimizer.state_dict()
    if len(loaded['param_groups'])!=1: raise ValueError('Unexpected optimizer groups')
    group=loaded['param_groups'][0]
    if len(group['params'])!=len(trainable): raise ValueError('Optimizer parameter count mismatch')
    names=[n for n,_ in trainable]
    name_bound='param_names' in group
    if name_bound and group['param_names']!=names: raise ValueError('Optimizer parameter order differs')
    compared=0
    for sid,values in state['optimizer']['state'].items():
        for key,value in values.items():
            actual=loaded['state'][sid][key]
            if torch.is_tensor(value):
                if actual.dtype!=value.dtype or not torch.equal(actual.detach().cpu(),value):
                    raise ValueError(f'Optimizer tensor mismatch: {sid}/{key}')
                compared+=1
            elif actual!=value: raise ValueError(f'Optimizer field mismatch: {sid}/{key}')
    for (_,param),sid in zip(trainable,group['params']):
        for key in ['exp_avg','exp_avg_sq']:
            if loaded['state'][sid][key].shape!=param.shape:
                raise ValueError(f'Optimizer moment shape mismatch: {sid}/{key}')
    steps=sorted({int(value['step']) for value in loaded['state'].values()})
    if steps!=[state['step']]: raise ValueError('Optimizer counters differ from global step')
    amp_dtype={'torch.bfloat16':torch.bfloat16,'torch.float16':torch.float16}[original['amp_dtype']]
    scaler=torch.amp.GradScaler('cuda',enabled=amp_dtype==torch.float16)
    scaler.load_state_dict(state['scaler'])
    if scaler.state_dict()!=state['scaler']: raise ValueError('Scaler mismatch')
    pre=PolicyProcessorPipeline.from_pretrained(checkpoint,config_filename='policy_preprocessor.json')
    post=PolicyProcessorPipeline.from_pretrained(checkpoint,config_filename='policy_postprocessor.json',
        to_transition=policy_action_to_transition,to_output=transition_to_policy_action)
    rng_available='torch_rng' in state and 'cuda_rng' in state
    if rng_available:
        if len(state['cuda_rng'])!=torch.cuda.device_count(): raise ValueError('CUDA RNG device count differs')
        torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
        if not torch.equal(torch.get_rng_state(),state['torch_rng']): raise ValueError('CPU RNG mismatch')
        if not all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),state['cuda_rng'])):
            raise ValueError('CUDA RNG mismatch')
    report={'ok':True,'scope':'Synthetic checkpoint restoration only; zero optimizer updates',
        'model_tensors_exact':tensor_count,'trainable_tensors':len(trainable),
        'optimizer_tensors_exact':compared,'optimizer_step':steps,'scaler_enabled':scaler.is_enabled(),
        'rng_restored':rng_available,'optimizer_names_bound':name_bound,
        'parameter_order_sha256':hashlib.sha256(json.dumps([(n,list(p.shape)) for n,p in trainable]).encode()).hexdigest(),
        'state_dim':list(cfg.input_features['observation.state'].shape),
        'action_dim':list(cfg.output_features['action'].shape),
        'amp_dtype':str(amp_dtype),'actual_optimizer':{k:v for k,v in group.items() if k not in ['params','param_names']},
        'limitations':['No hardware or real task training','Original batch/noise absent; not exact next-step replay',
            'Older optimizer files use ordered parameters without names; use the same pinned architecture and trainable ordering']}
    return {'policy':policy,'optimizer':optimizer,'scaler':scaler,'pre':pre,'post':post,
            'amp_dtype':amp_dtype,'step':state['step']},report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--report',required=True)
    args=parser.parse_args()
    out=Path(args.report)
    if out.exists(): raise FileExistsError('Use a new report path; previous evidence is preserved')
    out.parent.mkdir(parents=True,exist_ok=True)
    report={'ok':False}
    try:
        run=Path(args.run_dir)
        inputs=[run/'checkpoint/model.safetensors',run/'optimizer.pt']
        before={str(p):sha256(p) for p in inputs}
        _,report=restore(run)
        if before!={str(p):sha256(p) for p in inputs}: raise RuntimeError('Input changed during restore')
        report['input_sha256']=before
    except Exception:
        report.update(ok=False,error=traceback.format_exc())
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report['ok'] else 1)
