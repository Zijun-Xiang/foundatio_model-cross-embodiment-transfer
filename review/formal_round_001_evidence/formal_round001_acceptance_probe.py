from __future__ import annotations
import argparse
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import time
import traceback
import types
import numpy as np

WORK=Path(__file__).resolve().parent
SOURCE=WORK/'formal_round001_snapshot/scripts/m0_offline_smolvla_check.py'
OUT=WORK/'formal_round001_injected_failures';OUT.mkdir(exist_ok=True)
tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'main','run_replay'}]
ns={'argparse':argparse,'json':json,'sys':sys,'time':time,'traceback':traceback,'OUT':OUT,
    'MODEL_ID':'injected-local-fixture','REVISION':'frozen-review-baseline','RELOAD_DIR':OUT,
    'BATCH_FILE':OUT/'offline_batch.pt'}
exec(compile(ast.Module(body=ast.parse('from __future__ import annotations').body+functions,type_ignores=[]),str(SOURCE),'exec'),ns)

class Tensor:
    def __init__(self,v): self.array=np.asarray(v)
    def to(self,*args,**kwargs): return self
    def cpu(self): return self
    def __sub__(self,other): return Tensor(self.array-other.array)
    def abs(self): return Tensor(np.abs(self.array))
    def max(self): return self.array.max()
    @property
    def shape(self): return self.array.shape
class Policy:
    def predict_action_chunk(self,*args,**kwargs): return Tensor(np.full((1,50,6),4.))
class PolicyType:
    @staticmethod
    def from_pretrained(*args,**kwargs): return Policy()
class ConfigType:
    @staticmethod
    def from_pretrained(*args,**kwargs): return types.SimpleNamespace(device='cpu')
class Pipeline:
    @staticmethod
    def from_pretrained(*args,**kwargs): return lambda value:value
def load(path):
    if Path(path).name=='offline_batch.pt': return {'batch':{},'noise':Tensor(np.zeros((1,50,32)))}
    return {'chunk':Tensor(np.zeros((1,50,6))),'actions':Tensor(np.zeros((1,50,6)))}
def mod(name,**attrs):
    m=types.ModuleType(name)
    for k,v in attrs.items(): setattr(m,k,v)
    sys.modules[name]=m
mod('torch',cuda=types.SimpleNamespace(is_available=lambda:False),no_grad=contextlib.nullcontext,load=load)
for name in ['lerobot','lerobot.policies','lerobot.policies.smolvla']: mod(name)
mod('lerobot.configs',PreTrainedConfig=ConfigType)
mod('lerobot.policies.smolvla.modeling_smolvla',SmolVLAPolicy=PolicyType)
mod('lerobot.processor',PolicyProcessorPipeline=Pipeline,policy_action_to_transition=None,transition_to_policy_action=None)

sys.argv=['review_fixture','--replay','--device','cpu']
with contextlib.redirect_stdout(io.StringIO()): replay_exit=ns['main']()
replay=json.loads((OUT/'offline_smolvla_replay_report.json').read_text(encoding='utf-8'))
assert replay['replay']['actions_max_abs_diff_vs_primary']==4.0
assert replay_exit==0 and replay['ok'] is True

def injected_primary(report,device):
    report.update(weights={'missing_keys':['fixture.weight'],'unexpected_keys':[]},inference={'finite':False},replay_subprocess={'exit_code':9},target12_processor={'action_roundtrip_max_abs_diff':100.})
ns['run_primary']=injected_primary
sys.argv=['review_fixture','--device','cpu']
with contextlib.redirect_stdout(io.StringIO()): primary_exit=ns['main']()
primary=json.loads((OUT/'offline_smolvla_report.json').read_text(encoding='utf-8'))
assert primary_exit==0 and primary['ok'] is True
result={'scope':'frozen AST main/run_replay, in-memory stub policy/tensors; no model execution or downloads',
        'mismatch_replay':{'difference':4.0,'ok':replay['ok'],'exit_code':replay_exit},
        'injected_failed_metrics':{'missing_keys':primary['weights']['missing_keys'],'finite':primary['inference']['finite'],'child_exit_code':primary['replay_subprocess']['exit_code'],'target12_error':100.,'ok':primary['ok'],'exit_code':primary_exit}}
(WORK/'formal_round001_acceptance_results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
