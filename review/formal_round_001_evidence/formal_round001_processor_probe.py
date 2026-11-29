from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from safetensors.torch import load_file
from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor import PolicyProcessorPipeline, policy_action_to_transition, transition_to_policy_action

ROOT=Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
WORK=Path(__file__).resolve().parent
SNAPSHOT=WORK/'formal_round001_snapshot'
DEST=WORK/'formal_round001_processor_resave'
RESULT=WORK/'formal_round001_processor_results.json'
def processors(path):
    pre=PolicyProcessorPipeline.from_pretrained(path,config_filename='policy_preprocessor.json',overrides={'device_processor':{'device':'cpu'}})
    post=PolicyProcessorPipeline.from_pretrained(path,config_filename='policy_postprocessor.json',to_transition=policy_action_to_transition,to_output=transition_to_policy_action)
    return pre,post
def batch_for(x):
    return {'observation.state':x.clone(),'action':x.clone(),'task':['offline reviewer sample'],**{f'observation.images.camera{i}':torch.zeros(1,3,256,256) for i in range(1,4)}}

reload_mode='--reload' in sys.argv
x=torch.tensor([[1000.,3096.,2000.,3000.,2048.,2033.,1100.,3000.,2100.,2900.,2000.,1500.]])
if not reload_mode:
    original=json.loads((SNAPSHOT/'outputs/m0/offline_smolvla_report.json').read_text(encoding='utf-8'))
    source=Path(original['download']['local_path'])
    cfg=PreTrainedConfig.from_pretrained(source);cfg.device='cpu'
    pre,post=make_pre_post_processors(cfg,pretrained_path=source,preprocessor_overrides={'device_processor':{'device':'cpu'}})
    sx=torch.tensor([[7.,-9.,11.,13.,17.,19.]])
    prepared=pre(batch_for(sx)); nonzero=torch.arange(12,dtype=torch.float32).reshape(1,2,6)-5
    post_value=post(nonzero.clone())
    ns=next(s for s in pre.steps if type(s).__name__=='NormalizerProcessorStep')
    ps=next(s for s in post.steps if type(s).__name__=='UnnormalizerProcessorStep')
    source_check={'pre_stats_keys':sorted(ns._tensor_stats),'post_stats_keys':sorted(ps._tensor_stats),'features':sorted(ns.features),
                  'state_nonzero_identity':bool(torch.equal(prepared['observation.state'],sx)),
                  'action_nonzero_identity':bool(torch.equal(prepared['action'],sx)),
                  'post_nonzero_identity':bool(torch.equal(post_value,nonzero))}
    assert all(source_check[k] for k in ['state_nonzero_identity','action_nonzero_identity','post_nonzero_identity'])
    pre12,post12=processors(ROOT/'outputs/m0/reload_test/target12')
    out=pre12(batch_for(x));back=post12(out['action'].clone())
    rng=np.random.default_rng(7); samples=rng.normal(np.linspace(500,3500,12),np.linspace(5,400,12),size=(4000,12))
    expected=torch.tensor((x.numpy()-samples.mean(axis=0))/samples.std(axis=0),dtype=torch.float32)
    difference=float((out['observation.state']-expected).abs().max())
    assert torch.isfinite(out['observation.state']).all() and difference<1e-5
    assert float((back-x).abs().max())<1e-5
    DEST.mkdir(exist_ok=True);pre12.save_pretrained(DEST);post12.save_pretrained(DEST)
    ref={'state':out['observation.state'].tolist(),'action':out['action'].tolist(),'back':back.tolist()}
    (DEST/'review_reference.json').write_text(json.dumps(ref),encoding='utf-8')
    result={'scope':'real local processors, CPU, cached tokenizer, no model instantiation/download/hardware',
            'source_checkpoint_processors':source_check,
            'target12_first_process':{'pid':os.getpid(),'state_shape':list(out['observation.state'].shape),'action_shape':list(out['action'].shape),'max_abs_diff_to_independent_numpy':difference,'roundtrip_max_abs_diff':float((back-x).abs().max()),'resave_dir':str(DEST)}}
else:
    result=json.loads(RESULT.read_text(encoding='utf-8'));ref=json.loads((DEST/'review_reference.json').read_text(encoding='utf-8'))
    pre12,post12=processors(DEST);out=pre12(batch_for(x));back=post12(out['action'].clone())
    state_diff=float((out['observation.state']-torch.tensor(ref['state'])).abs().max())
    action_diff=float((out['action']-torch.tensor(ref['action'])).abs().max())
    back_diff=float((back-x).abs().max())
    assert os.getpid()!=result['target12_first_process']['pid']
    assert all(np.isfinite(v) and v<1e-5 for v in [state_diff,action_diff,back_diff])
    result['target12_fresh_process_reload']={'pid':os.getpid(),'state_max_abs_diff':state_diff,'action_max_abs_diff':action_diff,'roundtrip_max_abs_diff':back_diff,'passed':True}
RESULT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
