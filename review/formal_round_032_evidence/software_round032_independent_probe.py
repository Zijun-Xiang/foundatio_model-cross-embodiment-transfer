import datetime,hashlib,json,math,os,pathlib,shutil,subprocess,sys
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round032_snapshot';R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer');O=W/'software_round032_probe_cases';assert not O.exists();O.mkdir()
os.environ.update(PYTHONPATH=str(S/'src')+os.pathsep+str(S/'vendor/lerobot-nexarm/src'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',HF_DATASETS_CACHE='work/c32r')
sys.dont_write_bytecode=True;sys.path[:0]=[str(S/'src'),str(S/'vendor/lerobot-nexarm/src')];os.chdir(W.parent)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe(v):
 if isinstance(v,float) and not math.isfinite(v):return str(v)
 if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [safe(x) for x in v]
 return v
def reject(v):raise ValueError('invalid JSON constant '+v)
def strict_read(p):return json.loads(p.read_text(encoding='utf-8'),parse_constant=reject)
def cli_verify(d):
 argv=[str(R/'.venv/Scripts/python.exe'),str(S/'scripts/m3_train_step_check.py'),'--verify',str(d)]
 p=subprocess.run(argv,cwd=W.parent,env=os.environ.copy(),capture_output=True,text=True,encoding='utf-8')
 return {'argv':argv,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
import numpy as np,torch
from accelerate import Accelerator
from nexarm_transfer.train_step import PreStepGuard,NonFiniteBeforeStep,finalize_run,verify_run_manifest,strict_json_dumps
from lerobot.scripts.lerobot_train import update_policy
from lerobot.utils.logging_utils import AverageMeter,MetricsTracker
torch.cuda.is_available=lambda:False
class Tiny(torch.nn.Module):
 def __init__(self,mode):
  super().__init__();self.weight=torch.nn.Parameter(torch.tensor([1.,2.,3.]));self.mode=mode;self.before_clip=None
  def hook(g):
   if self.mode=='nan_gradient':g=torch.full_like(g,float('nan'))
   elif self.mode=='inf_gradient':g=torch.full_like(g,float('inf'))
   elif self.mode=='huge_gradient':g=torch.full_like(g,1e30)
   self.before_clip=g.detach().clone();return g
  self.weight.register_hook(hook)
 def forward(self,b):
  loss=self.weight.square().sum()
  if self.mode=='nan_loss':loss=loss+float('nan')
  elif self.mode=='inf_loss':loss=loss+float('inf')
  elif self.mode=='negative_inf_loss':loss=loss-float('inf')
  return loss,{}
class StepSpy:
 def __init__(self,p):self.p=p;self.calls=0;self.param_groups=[{'lr':1e-4}];self.state={}
 def step(self):self.calls+=1 # NO numerical optimizer behavior, no weights/state written.
 def zero_grad(self):self.p.grad=None
 def state_dict(self):return {'state':{},'param_groups':[{'lr':1e-4}]}
class SchedulerSpy:
 def __init__(self):self.calls=0
 def step(self):self.calls+=1
 def state_dict(self):return {'calls':self.calls}
def tracker(acc):return MetricsTracker(1,1,1,{k:AverageMeter(k,':.3f') for k in ['loss','grad_norm','lr','update_s','dataloading_s','gpu_mem_gb']},initial_step=0,accelerator=acc)
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Targeted norm/strict JSON closure. True locked update_policy on tiny CPU models with StepSpy. No SmolVLA/model checkpoint/GPU/numerical optimizer steps.','cases':[]}
acc=Accelerator(cpu=True,mixed_precision='no',step_scheduler_with_optimizer=False)
cases=[('finite',10),('nan_loss',10),('inf_loss',10),('negative_inf_loss',10),('nan_gradient',10),('inf_gradient',10),('huge_gradient',10),('finite',0),('huge_gradient',0)]
for mode,clip in cases:
 p=Tiny(mode);before=p.weight.detach().clone();opt=StepSpy(p.weight);sched=SchedulerSpy();torch_clip_before=torch.nn.utils.clip_grad_norm_;acc_had_attr='clip_grad_norm_' in acc.__dict__;acc_attr=acc.__dict__.get('clip_grad_norm_')
 guard=PreStepGuard(p,opt,sched,acc);error=None;metrics=tracker(acc)
 try:metrics,unused=update_policy(metrics,p,{},opt,clip,accelerator=acc,lr_scheduler=sched)
 except NonFiniteBeforeStep as e:error=str(e)
 finally:guard.restore()
 assert torch.nn.utils.clip_grad_norm_ is torch_clip_before
 assert ('clip_grad_norm_' in acc.__dict__)==acc_had_attr and acc.__dict__.get('clip_grad_norm_') is acc_attr
 assert torch.equal(p.weight,before) and not opt.state
 if mode=='finite':assert error is None and opt.calls==1 and sched.calls==1 and guard.completed==1 and guard.blocked==0
 else:assert error is not None and opt.calls==0 and sched.calls==0 and guard.completed==0 and guard.blocked==1
 if mode=='huge_gradient':
  assert guard.pre_clip_all_finite and math.isfinite(guard.pre_clip_norm_fp64) and guard.clip_norm_returned==float('inf')
  assert 'grad_norm_not_finite_at_clip' in error
 name=mode+'_clip'+str(clip);d=O/name;d.mkdir()
 fixture={'scope':'review-only StepSpy fixture; numerical optimizer steps=0','passed':mode=='finite','update_count':guard.completed,'optimizer_steps_completed':guard.completed,'guard':guard.summary(),'problems':{'blocked':error} if error else {},'finite_value':1.5,'finite_int':7,'boolean':False,'nested':{'sample':[np.float32(float('nan')),np.float64(float('inf')),-float('inf'),None]}}
 finalize_run(d,fixture);parsed=strict_read(d/'report.json')
 assert parsed['passed']==(mode=='finite') and parsed['optimizer_steps_completed']==(1 if mode=='finite' else 0)
 assert type(parsed['finite_value']) is float and parsed['finite_value']==1.5 and type(parsed['finite_int']) is int and parsed['finite_int']==7 and parsed['boolean'] is False
 assert parsed['nested']['sample']==[{'non_finite':'NaN','value':None},{'non_finite':'+Infinity','value':None},{'non_finite':'-Infinity','value':None},None]
 if mode in ('nan_loss','inf_loss','negative_inf_loss'):
  tag={'nan_loss':'NaN','inf_loss':'+Infinity','negative_inf_loss':'-Infinity'}[mode]
  assert parsed['guard']['last_loss']=={'non_finite':tag,'value':None}
 if mode=='huge_gradient':assert parsed['guard']['clip']['norm_returned_by_locked_clip']=={'non_finite':'+Infinity','value':None}
 assert verify_run_manifest(d)==[]
 man=strict_read(d/'manifest.json');assert man['files']['report.json']==sha(d/'report.json')
 rep['cases'].append({'case':name,'loss_mode':mode,'clip':clip,'error':error,'guard':safe(guard.summary()),'underlying_step_calls':opt.calls,'scheduler_calls':sched.calls,'parameter_values_unchanged_by_spy':True,'optimizer_state_empty':True,'torch_clip_and_accelerator_restored':True,'strict_report':str(d/'report.json'),'strict_report_sha256':sha(d/'report.json'),'strict_JSON_and_final_binding_pass':True})
# Exercise final bytes via the unchanged real verification CLI, without repeating the old file matrix.
positive=O/'huge_gradient_clip10';rep['verify_positive']=cli_verify(positive);assert rep['verify_positive']['exit_code']==0
negative=O/'tampered_strict_report';shutil.copytree(positive,negative)
value=strict_read(negative/'report.json');value['passed']=True
(negative/'report.json').write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
rep['verify_tampered']=cli_verify(negative);assert rep['verify_tampered']['exit_code']==1
assert 'sha256_mismatch:report.json' in rep['verify_tampered']['stdout']
# Sidecar identity is retained; original file hashes were already checked by the freezer.
prev=W/'software_round031_snapshot'
rep['sidecar_files_unchanged']={}
for suffix in ['20261129T110156_d3ac91da','20261129T110614_be5a284e']:
 rel='outputs/m3/train_step_'+suffix+'/binding_correction_round31.json';rep['sidecar_files_unchanged'][rel]=sha(S/rel)==sha(prev/rel);assert rep['sidecar_files_unchanged'][rel]
rep['assertions_passed']=True
(W/'software_round032_independent_results.json').write_text(json.dumps(safe(rep),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'passed':True,'cases':len(rep['cases']),'norm_overflow_underlying_steps':[x['underlying_step_calls'] for x in rep['cases'] if x['loss_mode']=='huge_gradient'],'all_strict_and_bound':all(x['strict_JSON_and_final_binding_pass'] for x in rep['cases']),'clip_restored':all(x['torch_clip_and_accelerator_restored'] for x in rep['cases']),'cli_exits':[rep['verify_positive']['exit_code'],rep['verify_tampered']['exit_code']]}))
