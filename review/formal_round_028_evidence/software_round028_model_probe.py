"""One independently instrumented real CPU mask-chain replay. No backward, optimizer, network, or source changes."""
import collections,hashlib,json,os,pathlib,sys,time
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round028_snapshot'
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',HF_DATASETS_CACHE='work/c28r',CUDA_VISIBLE_DEVICES='')
sys.path[:0]=[str(S/'src'),str(S/'vendor/lerobot-nexarm/src')]
import torch
from safetensors import safe_open
from lerobot.policies import factory
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from nexarm_transfer.mask_chain import mask_chain_check
torch.set_num_threads(8);torch.manual_seed(20261129)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def clones(d):return {k:(v.detach().cpu().clone() if isinstance(v,torch.Tensor) else list(v) if isinstance(v,list) else v) for k,v in d.items()}
observed={'batch_records':[]};raw_processed=[];core_outputs=[];held={}
real_factory=factory.make_pre_post_processors
def factory_hook(config,*args,**kwargs):
 pre,post=real_factory(config,*args,**kwargs)
 held['config']=config;held['stats']=kwargs['dataset_stats']
 class Wrapped:
  def __getattr__(self,name):return getattr(pre,name)
  def __call__(self,b):
   before=clones(b);out=pre(b);after=clones(out);raw_processed.append((before,after));return out
 return Wrapped(),post
factory.make_pre_post_processors=factory_hook
real_load=SmolVLAPolicy.from_pretrained
def load_hook(cls,path,*args,**kwargs):
 weight=pathlib.Path(path)/'model.safetensors';before=sha(weight)
 model=real_load(path,*args,**kwargs);held['policy']=model
 sd=model.state_dict();dtype_counts=collections.Counter(str(v.dtype) for v in sd.values());numel=collections.Counter()
 for v in sd.values():numel[str(v.dtype)]+=v.numel()
 with safe_open(str(weight),framework='pt',device='cpu') as f:
  source_keys=set(f.keys());model_keys=set(sd);mismatch=[];source_dtypes=collections.Counter()
  for k in sorted(source_keys & model_keys):
   source=f.get_tensor(k);actual=sd[k].detach().cpu();source_dtypes[str(source.dtype)]+=1
   if source.shape!=actual.shape or not torch.equal(source.to(actual.dtype),actual):mismatch.append(k)
 observed['checkpoint']={'path':str(weight),'sha256_before':before,'sha256_after':sha(weight),'source_keys':len(source_keys),'model_keys':len(model_keys),'missing':sorted(source_keys-model_keys),'extra':sorted(model_keys-source_keys),'value_mismatches_after_destination_dtype_cast':mismatch,'loaded_tensor_dtypes':dict(dtype_counts),'loaded_numel_by_dtype':dict(numel),'source_tensor_dtypes':dict(source_dtypes)}
 assert not mismatch and source_keys==model_keys and before==observed['checkpoint']['sha256_after']
 original=model.model.forward
 def core_hook(*a,**kw):
  out=original(*a,**kw);core_outputs.append(out.detach().cpu().clone());return out
 model.model.forward=core_hook
 return model
SmolVLAPolicy.from_pretrained=classmethod(load_hook)
t=time.perf_counter()
report=mask_chain_check(S/'outputs/m3/rehearsal_round27',chunk=10,batch_size=2,max_batches=3,run_model=True,device='cpu')
assert report['passed'],report['problems']
# Compare actual deep snapshots, rather than the implementation's shallow raw dict.
segments=json.loads((S/'outputs/m3/rehearsal_round27/meta/nexarm_segments.json').read_text())['segments']
stats=held['stats']
for raw,proc in raw_processed:
 indices=raw['index'].tolist();expected=[]
 for idx in indices:
  matches=[s for s in segments if s['row_from']<=idx<s['row_to']];assert len(matches)==1
  expected.append([idx+j>=matches[0]['row_to'] for j in range(10)])
 assert raw['action_is_pad'].dtype==proc['action_is_pad'].dtype==torch.bool
 assert raw['action_is_pad'].shape==proc['action_is_pad'].shape==(len(indices),10)
 assert raw['action_is_pad'].tolist()==expected and torch.equal(raw['action_is_pad'],proc['action_is_pad'])
 errors={}
 for key in ['observation.state','action']:
  mean=torch.as_tensor(stats[key]['mean'],dtype=raw[key].dtype);std=torch.as_tensor(stats[key]['std'],dtype=raw[key].dtype)
  expected_values=(raw[key]-mean)/std
  errors[key]=float((proc[key]-expected_values).abs().max())
  assert torch.allclose(proc[key],expected_values,rtol=1e-5,atol=1e-5)
 observed['batch_records'].append({'indices':indices,'mask':expected,'dtype':str(proc['action_is_pad'].dtype),'shape':list(proc['action_is_pad'].shape),'normalisation_max_errors':errors,'processor_language_keys':[k for k in proc if k.startswith('observation.language.')],
  'actual_image_shapes':{k:list(v.shape) for k,v in raw.items() if k.startswith('observation.images.') and not k.endswith('_is_pad')},'declared_visual_shapes':{k:list(v.shape) for k,v in held['config'].input_features.items() if k.startswith('observation.images.')}})
# Passive core-call captures from the running real model, with independent Boolean selection reductions.
assert len(core_outputs)==8,len(core_outputs)
pad=raw_processed[0][1]['action_is_pad'];base=core_outputs[0][...,:12];base_repeat=core_outputs[1][...,:12]
assert torch.equal(base,base_repeat)
manual=float(base[~pad].mean());unmasked=float(base.mean());variants={v['name']:v for v in report['stages']['C_training_entry']['variants']}
assert abs(manual-variants['baseline_with_mask']['loss'])<1e-5
assert abs(unmasked-variants['mask_removed_negative_control']['loss'])<1e-5
per_sample=[float(base[i][~pad[i]].mean()) for i in range(len(pad))]
assert torch.allclose(torch.tensor(per_sample),torch.tensor(variants['reduction_none']['per_sample']),rtol=1e-5,atol=1e-6)
assert variants['all_padded']['loss']==0 and variants['corrupt_one_valid_action']['delta_vs_baseline']!=0
padded_loss=core_outputs[-1][...,:12]
assert abs(float(padded_loss[~pad].mean())-variants['corrupt_padded_actions']['loss'])<1e-5
observed['real_core_forward_calls']=len(core_outputs)
observed['independent_loss_selection']={'masked_mean':manual,'unmasked_mean':unmasked,'per_sample':per_sample,'padded_corruption_valid_mean':float(padded_loss[~pad].mean()),'baseline_repeat_exact':True,'baseline_per_element_dtype':str(base.dtype),'mask_padded_count':int(pad.sum()),'mask_valid_count':int((~pad).sum())}
observed['elapsed_seconds']=time.perf_counter()-t
observed['backward_steps']=0;observed['optimizer_steps']=0;observed['all_parameters_on_CPU']=all(p.device.type=='cpu' for p in held['policy'].parameters())
assert observed['all_parameters_on_CPU']
out={'assertions_passed':True,'scope':__doc__,'actual_lerobot_path':sys.modules['lerobot'].__file__,'observed':observed,'implementation_report':report}
(W/'software_round028_model_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'passed':report['passed'],'loaded_dtypes':observed['checkpoint']['loaded_tensor_dtypes'],'weight_mismatches':observed['checkpoint']['value_mismatches_after_destination_dtype_cast'],'core_calls':len(core_outputs),'reported_forwards':report['metrics']['C']['forwards'],'loss':observed['independent_loss_selection'],'elapsed_seconds':observed['elapsed_seconds']},indent=2))
