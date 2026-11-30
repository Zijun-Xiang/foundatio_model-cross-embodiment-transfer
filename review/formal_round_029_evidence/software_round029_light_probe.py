import contextlib, datetime, hashlib, itertools, json, os
from pathlib import Path
import subprocess, sys, time
W=Path(__file__).resolve().parent
S=W/'software_round029_snapshot'
R=Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
os.environ.update(PYTHONPATH=str(S/'src')+os.pathsep+str(S/'vendor/lerobot-nexarm/src'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_CACHE='work/c29r',NEXARM_SKIP_MODEL_TESTS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false')
sys.dont_write_bytecode=True
sys.path[:0]=[str(S/'src'),str(S/'vendor/lerobot-nexarm/src')]
os.chdir(W.parent)
t=time.perf_counter()
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'P3-only; no model load/forward/backward/GPU, no full suite or old reader matrix','source':str(S)}
argv=[str(R/'.venv/Scripts/python.exe'),'-m','pytest',str(S/'tests/test_mask_chain.py'),'-c',str(S/'pyproject.toml'),'-o','addopts=','-q','-p','no:cacheprovider','-k','test_chw_from_feature_maps_by_axis_name_and_rejects_bad_shapes or test_call_counter_and_dtype_histogram']
with (W/'software_round029_pytest.log').open('w',encoding='utf-8') as out:
    p=subprocess.run(argv,cwd=W.parent,env=os.environ.copy(),stdout=out,stderr=subprocess.STDOUT)
rep['pytest']={'argv':argv,'exit_code':p.returncode};assert p.returncode==0
import torch
from nexarm_transfer import mask_chain as mc
assert Path(mc.__file__).is_relative_to(S)
by={'height':24,'width':32,'channels':3}
rep['permutations']=[]
for names in itertools.permutations(by):
    v=mc.chw_from_feature({'names':list(names),'shape':[by[n] for n in names]})
    assert v==(3,24,32)
    rep['permutations'].append({'names':list(names),'shape':list(v)})
class Core(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.weight=torch.nn.Parameter(torch.ones(3,4,dtype=torch.bfloat16));self.register_buffer('offset',torch.ones(3,dtype=torch.float32))
    def forward(self,x):return x*2
class Policy(torch.nn.Module):
    def __init__(self):super().__init__();self.model=Core();self.extra=torch.nn.Parameter(torch.ones(5,dtype=torch.float32))
    def forward(self,x):return self.model(x)
p=Policy();cp=mc.CallCounter(p,'forward');cc=mc.CallCounter(p.model,'forward')
for i in range(6):assert p(torch.tensor(float(i))).item()==2*i
for i in range(2):assert p.model.forward(torch.tensor(float(i))).item()==2*i
rep['counter_check']={'policy':cp.calls,'core_total':cc.calls,'core_direct':cc.calls-cp.calls}
assert rep['counter_check']=={'policy':6,'core_total':8,'core_direct':2}
cp.restore();cc.restore();assert p(torch.tensor(3.)).item()==6 and cp.calls==6 and cc.calls==8
rep['dtype_check']=mc.dtype_histogram(p)
assert rep['dtype_check']=={'tensors_by_dtype':{'float32':2,'bfloat16':1},'numel_by_dtype':{'float32':8,'bfloat16':12}}
# Actual published non-square PNG data -> DataLoader -> fresh processor, without loading policy weights.
root=S/'outputs/m3/rehearsal_round27'
positive=mc.mask_chain_check(root,chunk=10,batch_size=2,max_batches=1,run_model=False,device='cpu')
assert positive['passed'],positive
rep['positive']=positive
# Review-only injection of the former C,W,H bug; the new runtime shape check must reject it.
original=mc.chw_from_feature
def former_reversal(f):return tuple(int(x) for x in f['shape'][::-1])
mc.chw_from_feature=former_reversal
try:negative=mc.mask_chain_check(root,chunk=10,batch_size=2,max_batches=1,run_model=False,device='cpu')
finally:mc.chw_from_feature=original
assert not negative['passed'] and not negative['checks']['A_mask_present_bool_shaped_and_segment_consistent'],negative
assert any('visual_feature_shape' in p and 'differs_from_tensor_tail' in p for p in negative['problems']['A']),negative
rep['former_CWH_negative']=negative
rep['elapsed_s']=time.perf_counter()-t
(W/'software_round029_light_results.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'pytest_exit':p.returncode if isinstance(p,subprocess.CompletedProcess) else rep['pytest']['exit_code'],'permutations':len(rep['permutations']),'counter':rep['counter_check'],'dtype':rep['dtype_check'],'positive_pass':positive['passed'],'former_CWH_pass':negative['passed'],'negative_problems':negative['problems'],'elapsed_s':rep['elapsed_s']}))
