import datetime,hashlib,json,math,os,pathlib,subprocess,sys,time,copy
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round031_snapshot';R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer');O=W/'software_round031_probe_cases';assert not O.exists();O.mkdir()
os.environ.update(PYTHONPATH=str(S/'src')+os.pathsep+str(S/'vendor/lerobot-nexarm/src'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',HF_DATASETS_CACHE='work/c31r')
sys.dont_write_bytecode=True;sys.path[:0]=[str(S/'src'),str(S/'vendor/lerobot-nexarm/src')];os.chdir(W.parent)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def safe(v):
 if isinstance(v,float) and not math.isfinite(v):return str(v)
 if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [safe(x) for x in v]
 return v
def cli(*args):
 argv=[str(R/'.venv/Scripts/python.exe'),str(S/'scripts/m3_train_step_check.py'),*map(str,args)]
 p=subprocess.run(argv,cwd=W.parent,env=os.environ.copy(),capture_output=True,text=True,encoding='utf-8')
 return {'argv':argv,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
from nexarm_transfer.train_step import finalize_run,verify_run_manifest,PreStepGuard,NonFiniteBeforeStep,ENTRY_CHECKS_REQUIRED_BEFORE_UPDATE,entry_blockers
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'New binding and pre-step guard only. No SmolVLA/model weights/GPU/numerical optimizer step. Tiny CPU forward/backward with StepSpy is explicitly distinguished.'}
# Verify both additive correction records against the actual historical files without changing them.
rep['corrections']=[]
for suffix in ['20261129T110156_d3ac91da','20261129T110614_be5a284e']:
 rel='outputs/m3/train_step_'+suffix;d=R/rel;c=read(S/rel/'binding_correction_round31.json')
 matches={p:sha(d/p)==v for p,v in c['corrected_files'].items()}
 assert all(matches.values()) and len(matches)==127
 assert sha(d/'manifest.json')==c['original_manifest_sha256'] and sha(d/'report.json')==c['actual_report_sha256']
 rep['corrections'].append({'run':rel,'matched_entries':len(matches),'all_match':True,'correction_sha256':sha(S/rel/'binding_correction_round31.json'),'original_manifest_sha256':sha(d/'manifest.json'),'report_sha256':sha(d/'report.json'),'mismatches_preserved':c['mismatched_entries']})
# Real finalize + CLI verify positive/negative. Each mutation has its own reviewer-owned directory.
rep['file_controls']=[]
for name in ['finite_positive','tampered_report','tampered_input','unlisted_input']:
 d=O/name;d.mkdir();(d/'input.bin').write_bytes(b'original');finalize_run(d,{'passed':True,'command':'review finite file control','update_count':0})
 if name=='tampered_report':(d/'report.json').write_text(json.dumps({'passed':True,'command':'changed'}),encoding='utf-8')
 if name=='tampered_input':(d/'input.bin').write_bytes(b'changed')
 if name=='unlisted_input':(d/'extra.bin').write_bytes(b'extra')
 r=cli('--verify',d);assert r['exit_code']==(0 if name=='finite_positive' else 1),r
 rep['file_controls'].append({'case':name,'result':r})
# Actual CLI's safe early-exit path, no dataset/model/optimizer available.
early=cli('--out-root',O/'cli_runs','--device','cpu','--dataset-root',O/'absent_dataset','--run-id','earlyexit')
early_dir=O/'cli_runs/train_step_earlyexit';assert early['exit_code']==1 and (early_dir/'report.json').exists(),early
early_rep=read(early_dir/'report.json');assert not early_rep['passed'] and early_rep['update_count']==0 and early_rep['optimizer_step_requests']==0
early_verify=cli('--verify',early_dir);assert early_verify['exit_code']==0
rep['actual_cli_early_exit']={'run':early,'verify':early_verify,'saved_report':early_rep}
import torch
from accelerate import Accelerator
from lerobot.scripts.lerobot_train import update_policy
from lerobot.utils.logging_utils import AverageMeter,MetricsTracker
torch.cuda.is_available=lambda:False
class Tiny(torch.nn.Module):
 def __init__(self,mode):
  super().__init__();self.weight=torch.nn.Parameter(torch.tensor([1.,2.,3.]));self.mode=mode;self.backward_before_clip=None
  def hook(g):
   if self.mode=='nan_gradient':g=torch.full_like(g,float('nan'))
   elif self.mode=='inf_gradient':g=torch.full_like(g,float('inf'))
   elif self.mode=='finite_gradient_norm_overflow':g=torch.full_like(g,1e30)
   self.backward_before_clip=g.detach().clone();return g
  self.weight.register_hook(hook)
 def forward(self,b):
  loss=self.weight.square().sum()
  if self.mode=='nan_loss':loss=loss+float('nan') # leaves finite derivatives: verifies the separate loss guard
  if self.mode=='inf_loss':loss=loss+float('inf')
  return loss,{}
class StepSpy:
 def __init__(self,p):self.p=p;self.calls=0;self.param_groups=[{'lr':1e-4}];self.state={};self.grads_at_call=[]
 def step(self):self.calls+=1;self.grads_at_call.append(self.p.grad.detach().clone()) # observation only, NO parameter/state update
 def zero_grad(self):self.p.grad=None
 def state_dict(self):return {'state':self.state,'param_groups':[{'lr':1e-4}]}
class ScheduleSpy:
 def __init__(self):self.calls=0
 def step(self):self.calls+=1
 def state_dict(self):return {'calls':self.calls}
acc=Accelerator(cpu=True,mixed_precision='no',step_scheduler_with_optimizer=False)
def tracker():return MetricsTracker(1,1,1,{k:AverageMeter(k,':.3f') for k in ['loss','grad_norm','lr','update_s','dataloading_s','gpu_mem_gb']},initial_step=0,accelerator=acc)
rep['guard_controls']=[]
for mode in ['finite_positive','nan_loss','inf_loss','nan_gradient','inf_gradient','finite_gradient_norm_overflow']:
 p=Tiny(mode);before=p.weight.detach().clone();opt=StepSpy(p.weight);sched=ScheduleSpy();guard=PreStepGuard(p,opt,sched);raised=None;metrics=tracker()
 try:metrics,output=update_policy(metrics,p,{},opt,10.,accelerator=acc,lr_scheduler=sched)
 except NonFiniteBeforeStep as e:raised=str(e)
 finally:guard.restore()
 g=p.backward_before_clip
 item={'case':mode,'raised':raised,'guard':guard.summary(),'underlying_step_calls':opt.calls,'scheduler_calls':sched.calls,'parameters_unchanged':torch.equal(before,p.weight),'optimizer_state_empty':not opt.state,'before_clip_all_finite':bool(torch.isfinite(g).all()),'before_clip_norm_float32':float(torch.linalg.vector_norm(g)),'before_clip_norm_float64':float(torch.linalg.vector_norm(g.double())),'reported_grad_norm':float(metrics.grad_norm.val),'post_clip_seen_by_underlying_step':[x.tolist() for x in opt.grads_at_call]}
 if mode=='finite_positive':assert raised is None and guard.completed==1 and opt.calls==1 and sched.calls==1
 elif mode=='finite_gradient_norm_overflow':assert raised is None and guard.completed==1 and opt.calls==1 and sched.calls==1 and not math.isfinite(float(metrics.grad_norm.val)) and bool(torch.isfinite(g).all())
 else:assert raised and guard.completed==0 and opt.calls==0 and sched.calls==0 and torch.equal(before,p.weight)
 # Use exactly the real finalizer and raw guard summary as train_step_diagnostic does on a block.
 if mode=='nan_loss':
  d=O/'nan_block_report';d.mkdir();finalize_run(d,{'passed':False,'update_count':0,'guard':guard.summary(),'stages':{'update':{'last_loss':guard.last_loss,'gradients':guard.grad_stats}}})
  def reject_constant(v):raise ValueError('nonstandard JSON constant '+v)
  strict_error=None
  try:json.loads((d/'report.json').read_text(encoding='utf-8'),parse_constant=reject_constant)
  except ValueError as e:strict_error=str(e)
  assert strict_error is not None and verify_run_manifest(d)==[]
  rep['nonfinite_failure_report']={'directory':str(d),'strict_json_error':strict_error,'manifest_problems':verify_run_manifest(d),'report_sha256':sha(d/'report.json'),'method':'actual finalize_run receives unmodified guard.summary, matching the diagnostic block-finalization path; no parameter optimizer executed'}
 rep['guard_controls'].append(safe(item))
all_true={k:True for k in ENTRY_CHECKS_REQUIRED_BEFORE_UPDATE}
rep['entry_blockers']={'positive':entry_blockers(all_true),'individual_false':{k:entry_blockers(dict(all_true,**{k:False})) for k in all_true}}
assert rep['entry_blockers']['positive']==[] and all(v==[k] for k,v in rep['entry_blockers']['individual_false'].items())
rep['assertions_passed']=True
(W/'software_round031_independent_results.json').write_text(json.dumps(safe(rep),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'passed':True,'correction_entries':[x['matched_entries'] for x in rep['corrections']],'file_cli_exits':[x['result']['exit_code'] for x in rep['file_controls']],'guard':[{k:x[k] for k in ['case','underlying_step_calls','scheduler_calls','reported_grad_norm']} for x in rep['guard_controls']],'failure_json':rep['nonfinite_failure_report']}))
