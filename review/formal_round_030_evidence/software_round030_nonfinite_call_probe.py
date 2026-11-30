import datetime,json,math,os,pathlib,sys
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round030_snapshot'
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True;sys.path[:0]=[str(S/'src'),str(S/'vendor/lerobot-nexarm/src')]
import torch
from accelerate import Accelerator
from lerobot.scripts.lerobot_train import update_policy
from lerobot.utils.logging_utils import AverageMeter,MetricsTracker
# CPU fault probe only: prevent the locked function's global hardware-availability branch from querying/resetting GPU metrics.
torch.cuda.is_available=lambda:False
class TinyPolicy(torch.nn.Module):
 def __init__(self,nan):super().__init__();self.weight=torch.nn.Parameter(torch.tensor(1.));self.nan=nan
 def forward(self,batch):
  loss=self.weight.square()*(float('nan') if self.nan else 1.)
  return loss,{'loss':float(loss.detach())}
class StepSpy:
 """Observes the real update_policy call order. Does NOT implement any optimizer or modify parameter values."""
 def __init__(self,p):self.p=p;self.calls=0;self.events=[];self.param_groups=[{'lr':0.0001}]
 def step(self):
  self.calls+=1;self.events.append({'event':'step_requested','gradient_finite':bool(torch.isfinite(self.p.grad).all()),'gradient':str(float(self.p.grad))})
 def zero_grad(self):self.events.append({'event':'zero_grad'});self.p.grad=None
acc=Accelerator(cpu=True,mixed_precision='no')
results=[]
for nan in [False,True]:
 policy=TinyPolicy(nan);spy=StepSpy(policy.weight)
 tracker=MetricsTracker(1,1,1,{'loss':AverageMeter('loss',':.3f',reduction='mean'),'grad_norm':AverageMeter('grdn',':.3f',reduction='mean'),'lr':AverageMeter('lr',':0.1e'),'update_s':AverageMeter('updt_s',':.3f',reduction='max'),'dataloading_s':AverageMeter('data_s',':.3f',reduction='max'),'gpu_mem_gb':AverageMeter('mem_gb',':.2f',reduction='max')},initial_step=0,accelerator=acc)
 tracker,out=update_policy(tracker,policy,{},spy,10,accelerator=acc)
 results.append({'case':'nonfinite_loss' if nan else 'finite_positive','step_requested':spy.calls,'events':spy.events,'loss':str(float(tracker.loss.val)),'loss_finite':math.isfinite(float(tracker.loss.val)),'grad_norm':str(float(tracker.grad_norm.val)),'weight_unchanged_because_spy_performs_no_update':float(policy.weight)==1.0})
assert results[0]['step_requested']==1 and results[0]['events'][0]['gradient_finite']
assert results[1]['step_requested']==1 and not results[1]['events'][0]['gradient_finite'] and not results[1]['loss_finite']
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Two tiny CPU forward/backward call-order probes of the real locked update_policy; StepSpy is not an optimizer and performs ZERO numerical updates. No full model or GPU.','update_policy_file':str(pathlib.Path(sys.modules[update_policy.__module__].__file__).resolve()),'results':results,'diagnostic_source_relation':'train_step.py:298-300 passes straight through to the real optimizer step; checks loss/grad finiteness only at 341-343 AFTER update_policy returns. Thus the wrapper does not provide the pre-step stop promised in its module/CLI docstrings. This does not invalidate finite gradients of the submitted positive run.'}
(W/'software_round030_nonfinite_call_results.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(rep,ensure_ascii=False))
