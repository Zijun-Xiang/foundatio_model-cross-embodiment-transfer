import datetime,hashlib,io,json,math,os,pathlib,sys,time
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round030_snapshot';R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
RUN='outputs/m3/train_step_20261129T110614_be5a284e';D=S/RUN
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='',HF_DATASETS_CACHE='work/c30r')
sys.dont_write_bytecode=True;sys.path[:0]=[str(S/'src'),str(S/'vendor/lerobot-nexarm/src')];os.chdir(W.parent)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def compare(a,b,path=''):
 if isinstance(a,torch.Tensor):
  assert isinstance(b,torch.Tensor) and a.dtype==b.dtype and tuple(a.shape)==tuple(b.shape) and torch.equal(a.cpu(),b.cpu()),path
 elif isinstance(a,dict):
  assert set(a)==set(b),path
  for k in a:compare(a[k],b[k],path+'/'+str(k))
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b),path
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
 else:assert a==b,(path,a,b)
t=time.perf_counter();rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'CPU artifact verification and strict load only; ZERO forward/backward/optimizer.step; existing outputs remain untouched','run':str(D)}
import numpy as np, torch
import pyarrow.parquet as pq
from PIL import Image
from safetensors.torch import load_file
torch.set_num_threads(8)
rep['torch_detects_cuda_hardware']=torch.cuda.is_available()  # Detection may remain true on this Windows host; all tensors/model are explicitly CPU.
manifest=read(D/'manifest.json');report=read(D/'report.json');cfg_path=D/'checkpoint_after_step'
rep['manifest_check']={k:sha(D/k)==v for k,v in manifest['files'].items()}
assert [k for k,v in rep['manifest_check'].items() if not v]==['report.json']
rep['manifest_defect']={'declared_report':manifest['files']['report.json'],'actual_report':sha(D/'report.json'),'report_sha256_excluded_flag':manifest['report_sha256_excluded'],'final_command':report['command']}
raw=torch.load(D/'raw_batch.pt',map_location='cpu',weights_only=True);processed=torch.load(D/'processed_batch.pt',map_location='cpu',weights_only=True)
rows=pq.read_table(D/'dataset/data/chunk-000/file-000.parquet').to_pylist();segments=read(D/'dataset/meta/nexarm_segments.json')['segments']
index=int(raw['index'].item());seg=next(s for s in segments if s['row_from']<=index<s['row_to'])
ids=[min(index+i,seg['row_to']-1) for i in range(report['chunk'])]
by={int(x['index']):x for x in rows};expected_action=torch.tensor([[by[i]['action'] for i in ids]],dtype=torch.float32)
assert torch.equal(raw['action'],expected_action)
expected_state=torch.tensor(by[index]['observation.state'],dtype=torch.float32)
assert torch.equal(raw['observation.state'].reshape(-1),expected_state)
expected_mask=torch.tensor([[index+i>=seg['row_to'] for i in range(report['chunk'])]],dtype=torch.bool)
assert torch.equal(raw['action_is_pad'],expected_mask) and torch.equal(processed['action_is_pad'],expected_mask)
assert expected_mask.tolist()==[[False]*8+[True]*2]
image_shapes={}
for k,v in by[index].items():
 if k.startswith('observation.images.'):
  img=np.asarray(Image.open(io.BytesIO(v['bytes'])).convert('RGB')).copy()
  expected=torch.from_numpy(img).permute(2,0,1).float()/255.0
  assert torch.equal(raw[k].reshape(expected.shape),expected),k
  image_shapes[k]=list(expected.shape)
rep['saved_inputs']={'index':index,'action_source_indices':ids,'segment':seg,'mask':expected_mask.tolist(),'image_tails':image_shapes,'action_shape':list(raw['action'].shape),'state_shape':list(raw['observation.state'].shape),'raw_values_equal_data':True}
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
cfg=PreTrainedConfig.from_pretrained(cfg_path);assert isinstance(cfg,SmolVLAConfig);cfg.device='cpu'
stats=read(D/'dataset/meta/stats.json')
pre,post=make_pre_post_processors(cfg,dataset_stats=stats,preprocessor_overrides={'device_processor':{'device':'cpu'}})
raw_copy={k:(v.clone() if isinstance(v,torch.Tensor) else v) for k,v in raw.items()}
reprocessed=pre(raw_copy);compare(processed,reprocessed,'processor')
rep['processor']={'all_keys_values_dtypes_equal_saved':True,'steps':[type(s).__name__ for s in pre.steps],'stats_keys':sorted(stats),'device_override_for_review':'cpu; author saved processed tensors were detached to CPU'}
# Strict fresh load in the checkpoint's native parameter dtypes, without promoting BF16.
# This is intentionally different from prior FP32-trained smoke-checkpoint restoration.
policy=SmolVLAPolicy.from_pretrained(cfg_path,config=cfg,strict=True)
assert all(p.device.type=='cpu' for p in policy.parameters())
saved=load_file(str(cfg_path/'model.safetensors'));sd=policy.state_dict();compare(saved,sd,'strict_checkpoint')
base_path=pathlib.Path(report['stages']['initialisation']['checkpoint_path'])/'model.safetensors'
base_sha_before=sha(base_path);assert base_sha_before==report['stages']['initialisation']['checkpoint_model_sha256']
base=load_file(str(base_path));assert set(base)==set(saved)==set(sd)
names=list(policy.named_parameters());assert len(names)==500
trainable={n:p for n,p in names if p.requires_grad};frozen={n:p for n,p in names if not p.requires_grad};assert len(trainable)==155 and len(frozen)==345
changed=[];unchanged=[];frozen_changed=[];dtypes={};max_delta=0.;cast_pairs={}
for n,p in names:
 before=base[n].to(p.dtype);after=saved[n]
 assert tuple(before.shape)==tuple(after.shape) and after.dtype==p.dtype and bool(torch.isfinite(after).all()),n
 k=str(p.dtype).removeprefix('torch.');dtypes[k]=dtypes.get(k,0)+1
 pair=str(base[n].dtype)+' -> '+str(p.dtype);cast_pairs[pair]=cast_pairs.get(pair,0)+1
 same=torch.equal(before,after)
 if p.requires_grad:
  (unchanged if same else changed).append(n)
  max_delta=max(max_delta,float((after.float()-before.float()).abs().max()))
 elif not same:frozen_changed.append(n)
assert len(changed)==122 and len(unchanged)==33 and not frozen_changed
assert dtypes=={'float32':225,'bfloat16':275} or dtypes=={'bfloat16':275,'float32':225}
assert all(saved[n].dtype==torch.bfloat16 and 'norm' in n for n in unchanged)
rep['checkpoint']={'strict_load':True,'keys':len(sd),'every_loaded_dtype_and_value_equals_saved':True,'base_sha256':base_sha_before,'dtype_tensors':dtypes,'stored_base_to_loaded_dtype_pairs':cast_pairs,'trainable':len(trainable),'frozen':len(frozen),'trainable_changed':len(changed),'trainable_unchanged':len(unchanged),'unchanged_names':unchanged,'frozen_changed':frozen_changed,'max_abs_change':max_delta,'all_after_weights_finite':True}
opt_file=torch.load(D/'optimizer_after_step.pt',map_location='cpu',weights_only=True)
optimizer=cfg.get_optimizer_preset().build(policy.get_optim_params());scheduler=cfg.get_scheduler_preset().build(optimizer,1)
optimizer.load_state_dict(opt_file['optimizer']);scheduler.load_state_dict(opt_file['lr_scheduler'])
compare(opt_file['optimizer'],optimizer.state_dict(),'optimizer_restore');compare(opt_file['lr_scheduler'],scheduler.state_dict(),'scheduler_restore')
assert opt_file['step']==1 and opt_file['scaler'] is None
group=optimizer.param_groups[0];assert len(optimizer.param_groups)==1 and len(group['params'])==500
by_object={id(p):n for n,p in names};g_states=[];estimated_grad_sq=0.;unchanged_updates=[];step_values=[]
beta1,beta2=group['betas'];lr=report['stages']['update']['lr_used_for_the_step']
for p in group['params']:
 n=by_object[id(p)];st=optimizer.state.get(p)
 if p.requires_grad:
  assert st and set(st)=={'step','exp_avg','exp_avg_sq'}
  assert float(st['step'])==1 and st['exp_avg'].shape==p.shape and st['exp_avg_sq'].shape==p.shape
  assert st['exp_avg'].dtype==p.dtype and st['exp_avg_sq'].dtype==p.dtype
  assert all(bool(torch.isfinite(v).all()) for v in st.values())
  assert bool((st['exp_avg_sq']>=0).all())
  estimated_grad_sq+=float((st['exp_avg'].double()/(1-beta1)).square().sum())
  g_states.append({'name':n,'dtype':str(p.dtype),'step':float(st['step']),'first_moment_nonzero':bool(st['exp_avg'].ne(0).any()),'second_moment_nonzero':bool(st['exp_avg_sq'].ne(0).any())})
  if n in unchanged:
   # Arithmetic reconstruction from the stored first-step moments, NOT optimizer.step.
   predicted=base[n].to(p.dtype).clone()
   predicted.mul_(1-lr*group['weight_decay'])
   denom=st['exp_avg_sq'].sqrt().div_(math.sqrt(1-beta2)).add_(group['eps'])
   predicted.addcdiv_(st['exp_avg'],denom,value=-lr/(1-beta1))
   same=torch.equal(predicted,saved[n]);assert same,n
   unchanged_updates.append({'name':n,'reconstructed_native_dtype_update_equals_saved':same,'nonzero_moments':bool(st['exp_avg'].ne(0).any())})
 else:assert st is None,n
assert len(g_states)==155 and all(x['first_moment_nonzero'] for x in g_states)
rep['optimizer']={'strict_state_value_dtype_restore':True,'state_count':len(optimizer.state),'all_state_steps':sorted(set(x['step'] for x in g_states)),'frozen_without_optimizer_state':345,'all_moments_finite':True,'all_trainables_have_nonzero_first_moment':True,'param_group':{k:v for k,v in group.items() if k!='params'},'saved_step':opt_file['step'],'scaler':opt_file['scaler'],'scheduler':scheduler.state_dict(),'torch_rng_shape':list(opt_file['torch_rng'].shape),'cuda_rng_shapes':[list(v.shape) for v in opt_file['cuda_rng']],'estimated_post_clip_norm_from_quantized_first_moment':math.sqrt(estimated_grad_sq),'reported_post_clip_norm':report['stages']['update']['gradients']['post_clip_global_norm'],'native_arithmetic_of_33_unchanged':unchanged_updates,'gradients_not_saved_caveat':'Stored moments support finite first-step state, but the exact historical pre-clip gradients and norm are author run records, not independently observed backward in this review.'}
rep['per_parameter_optimizer_state']=g_states
assert sha(base_path)==base_sha_before
# Preserve the scope of all three attempts. Read existing first-run files; do not retrain or overwrite them.
rep['attempts']=[]
for suffix in ['20261129T110056_697d73e9','20261129T110156_d3ac91da','20261129T110614_be5a284e']:
 d=R/'outputs/m3'/('train_step_'+suffix);rp=d/'report.json';op=d/'optimizer_after_step.pt';cp=d/'checkpoint_after_step/model.safetensors'
 a={'directory':str(d),'report_exists':rp.exists(),'optimizer_state_exists':op.exists(),'checkpoint_exists':cp.exists()}
 if rp.exists():
  ar=read(rp);a.update(report_sha256=sha(rp),passed=ar['passed'],reported_update_count=ar['update_count'],reported_optimizer_steps=ar['optimizer_steps_counted'],initialisation=ar['stages']['initialisation']['kind'],base_checkpoint_sha256=ar['stages']['initialisation']['checkpoint_model_sha256'])
 if op.exists():
  before=sha(op);ao=torch.load(op,map_location='cpu',weights_only=True)
  a.update(optimizer_sha256=before,saved_step=ao['step'],state_count=len(ao['optimizer']['state']),state_steps=sorted(set(float(v['step']) for v in ao['optimizer']['state'].values())))
  assert sha(op)==before;del ao
 if cp.exists():a['checkpoint_sha256']=sha(cp)
 rep['attempts'].append(a)
rep['attempt_interpretation']='Three recorded attempts: attempt0 no saved update artifacts (author says aborted before update); attempt1 and attempt2 each store fresh-base initialization and 155 optimizer states at step1. This is two separately initialized one-step updates, not a continuous two-step run, and not one optimizer update over the entire stage. Exact historical execution count beyond these recorded artifacts is not independently observed.'
rep['elapsed_s']=time.perf_counter()-t;rep['assertions_passed']=True
(W/'software_round030_artifact_results.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'passed':True,'keys':len(sd),'trainable_changed':len(changed),'unchanged':len(unchanged),'frozen_changed':len(frozen_changed),'optimizer_states':len(optimizer.state),'estimated_gradient_norm':rep['optimizer']['estimated_post_clip_norm_from_quantized_first_moment'],'model_forwards':0,'optimizer_steps_executed':0,'elapsed_s':rep['elapsed_s']}))
