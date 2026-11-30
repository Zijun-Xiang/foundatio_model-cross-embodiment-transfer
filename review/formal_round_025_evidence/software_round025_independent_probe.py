"""Offline independent Round25 targeted FR24 closure: actual CaptureManager + two GuardedFollower/FakeFrameBus streams -> PNG/trace/rows."""
import dataclasses,hashlib,json,math,pathlib,shutil,subprocess,sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round025_snapshot';D=W/'software_round025_capture_cases'
assert not D.exists();D.mkdir();sys.path.insert(0,str(S/'src'))
from nexarm_transfer.capture import CaptureManager,FakeFrameSource,ScheduledFrame
from nexarm_transfer.fake_bus import FakeClock,FakeFrameBus,good_frame
from nexarm_transfer.guarded_follower import GuardedFollower
from nexarm_transfer.command_guard import JointLimits
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.bundle_recorder import EpisodeRecorder,TRACE_REL_PATH,REJECTIONS_REL_PATH,row_sha256,synthetic_image,load_png
from nexarm_transfer.dataset_check import check_dataset
ROLES=('zed_left','zed_right','wrist_left','wrist_right')
CAM={k:'observation.images.'+k for k in ['zed_left','wrist_left','wrist_right']}
GROUPS={'zed':['zed_left','zed_right'],'wl':['wrist_left'],'wr':['wrist_right']}
MODE={'width':32,'height':24,'fps':20,'pixel_format':'rgb8'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe(v):
 if isinstance(v,float) and not math.isfinite(v):return repr(v)
 if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [safe(x) for x in v]
 return v
def build(path,stall=False,override=False,reversed_names=False,vector=False,probe_gates=False):
 clock=FakeClock(99.9);src=[];offered=[];accepted=[];gates=[]
 for role in ROLES:
  ident='independent-'+role
  sched=[ScheduledFrame(start+i/20,i,start+i/20,payload=synthetic_image(ident,i)) for start in [100.] for i in range(4)
    if not (stall and role=='wrist_left' and start==100. and 4<=i<=9)]
  src.append(FakeFrameSource(ident,role,[MODE],sched,clock))
 cm=CaptureManager(src,GROUPS,clock=clock,wall_clock=lambda:1000.)
 buses={};arms={}
 for k,arm in enumerate(['left','right']):
  names=tuple(reversed(JOINT_NAMES)) if reversed_names and arm=='right' else JOINT_NAMES
  buses[arm]=FakeFrameBus([good_frame(tuple(1000+400*k+20*j+i for j in range(6))) for i in range(24)])
  arms[arm]=GuardedFollower(buses[arm],names,[JointLimits(n) for n in names],clock=clock)
  arms[arm].connect()
 rec=EpisodeRecorder(path,20,CAM,ROLES,.06)
 for ep,start in enumerate([100.]):
  clock.t=start-.1;cm.open_all(lambda role,modes:modes[0]);rec.start_episode()
  for i in range(4):
   tick=start+i/20+.02;samples={}
   clock.t=tick-.008;samples['left']=arms['left'].read_state()
   clock.t=tick-.003;samples['right']=arms['right'].read_state()
   clock.t=tick;cm.poll();bundle=cm.select_for_tick(tick-.005,.06,.05)
   state=[float({j.name:j.value for j in samples[a].joints}[name]) for a in ['left','right'] for name in JOINT_NAMES]
   action=[float(1200+20*j+i+ep) for j in range(12)]
   before_png=len(list(path.rglob('*.png'))) if path.exists() else 0
   if probe_gates and ep==0 and i==0:
    sr=samples['right'];js=list(sr.joints)
    variants=[('time_conflict',samples,tick-.04),
      ('duplicate_name',{**samples,'right':dataclasses.replace(sr,joints=tuple(js[:-1]+[dataclasses.replace(js[-1],name=js[0].name)]))},None),
      ('unknown_name',{**samples,'right':dataclasses.replace(sr,joints=tuple(js[:-1]+[dataclasses.replace(js[-1],name='unknown_joint')]))},None),
      ('missing_joint',{**samples,'right':dataclasses.replace(sr,joints=tuple(js[:-1]))},None)]
    for label,s,explicit in variants:
     ok,why=rec.record_tick(bundle,action=action,state_samples=s,state_sample_time_s=explicit)
     after_png=len(list(path.rglob('*.png'))) if path.exists() else 0
     gates.append({'label':label,'accepted':ok,'reasons':why,'rows':len(rec.rows['index']),'png_before':before_png,'png_after':after_png})
     assert not ok and len(rec.rows['index'])==0 and after_png==before_png
   if vector:ok,why=rec.record_tick(bundle,state=state,action=action)
   else:ok,why=rec.record_tick(bundle,action=action,state_samples=samples,state_sample_time_s=min(x.t for x in samples.values())+0.5e-6 if override else None)
   entry={'episode':ep,'offered_index':i,'clock':tick,'bundle_complete':bundle['complete'],'accepted':ok,'reasons':why,'state':state,'action':action,'bundle_session':bundle['session_id'],
      'samples':{a:dataclasses.asdict(s) for a,s in samples.items()}}
   offered.append(entry)
   if ok:
    entry['frames']={k:{'identity':v['frame'].identity,'seq':v['frame'].seq,'host_monotonic_s':v['frame'].host_monotonic_s,'payload_sha256':hashlib.sha256(v['frame'].payload.tobytes()).hexdigest()} for k,v in bundle['sources'].items()}
    accepted.append(entry)
   else:assert len(list(path.rglob('*.png')))==before_png
  rec.end_episode();cm.close_all()
 rec.finalize([0]);tr=pq.read_table(path/TRACE_REL_PATH).to_pydict();rows=pq.read_table(path/'data/chunk-000/file-000.parquet').to_pydict()
 info=json.loads((path/'meta/info.json').read_text())
 assert len(accepted)==len(rows['index'])==len(tr['index'])
 mismatch_names=[];mismatch_time=[]
 for i,e in enumerate(accepted):
  assert e['state']==rows['observation.state'][i] and e['action']==rows['action'][i]
  assert row_sha256(e['state'],e['action'])==tr['row_sha256'][i] and tr['session_id'][i]==e['bundle_session'] and tr['tick_now_s'][i]==e['clock']
  cams=json.loads(tr['cameras_json'][i]);sp=json.loads(tr['state_json'][i])
  for role in ROLES:
   fr=e['frames'][role];assert cams[role]['identity']==fr['identity'] and cams[role]['seq']==fr['seq'] and cams[role]['host_monotonic_s']==fr['host_monotonic_s']
   if role in CAM:
    arr=load_png(path/rows[CAM[role]][i]);assert hashlib.sha256(arr.tobytes()).hexdigest()==fr['payload_sha256']
  if not vector:
   for arm in ['left','right']:
    for attr in ['issuer','session','seq','generation','t','integrity']:assert sp['arms'][arm][attr]==e['samples'][arm][attr]
    assert sp['arms'][arm]['source_names']==[j['name'] for j in e['samples'][arm]['joints']]
    assert sp['arms'][arm]['source_values']==[float(j['value']) for j in e['samples'][arm]['joints']]
    assert sp['arms'][arm]['mapping']=={j['name']:arm+'_'+j['name']+'.pos' for j in e['samples'][arm]['joints']}
   actual=min(s['t'] for s in e['samples'].values())
   if tr['state_sample_time_s'][i]!=actual:mismatch_time.append({'row':i,'stored':tr['state_sample_time_s'][i],'min_source_arm_t':actual})
  source_names=[arm+'_'+j['name']+'.pos' for arm in ['left','right'] for j in e['samples'][arm]['joints']]
  if source_names!=info['features']['observation.state']['names']:mismatch_names.append({'row':i,'source_names':source_names,'declared_names':info['features']['observation.state']['names'],'values':rows['observation.state'][i]})
 return {'offered':offered,'accepted_count':len(accepted),'rejected_count':sum(not e['accepted'] for e in offered),'gate_probes':gates,
   'all_saved_pixels_exactly_match_selected_bundle_payload':True,'all_state_values_and_recorded_arm_refs_match_actual_read_state':not vector,
   'PNG_count':len(list(path.rglob('*.png'))),'state_time_mismatches':mismatch_time,'state_name_mismatches':mismatch_names,
   'actual_max_gap_s':max(float(np.diff([e['clock'] for e in accepted if e['episode']==ep]).max()) for ep in [0]),
   'stored_max_timestamp_step_s':max(float(np.diff([t for t,e in zip(rows['timestamp'],rows['episode_index']) if e==ep]).max()) for ep in [0]),
   'bus_calls':{a:b.calls for a,b in buses.items()},'command_write_count':sum(len(b.written) for b in buses.values())}
def clone(n):p=D/n;shutil.copytree(D/'baseline',p);return p
def edit_trace(p,fn):
 t=pq.read_table(p/TRACE_REL_PATH);v=t.to_pydict();fn(v);pq.write_table(pa.table(v,schema=t.schema),p/TRACE_REL_PATH)
def cam_mut(t,field,value):
 c=json.loads(t['cameras_json'][0]);c['zed_left'][field]=value;t['cameras_json'][0]=json.dumps(c)
r={'scope':__doc__,'chains':{},'cases':{},'CLI':{}}
for n,kw in [('baseline',{'probe_gates':True}),('reversed_right_joint_names',{'reversed_names':True}),('agreeing_time_within_tolerance',{'override':True}),('synthetic_vector_none_time',{'vector':True})]:
 r['chains'][n]=build(D/n,**kw)
def rebind_trace(p):
 rp=p/'meta/nexarm_stats_record.json';record=json.loads(rp.read_text())
 for ent in record['metadata_files']:
  if ent['path']==TRACE_REL_PATH:ent['sha256']=sha(p/TRACE_REL_PATH)
 rp.write_text(json.dumps(record),encoding='utf-8')
p=clone('time_in_range_not_min');edit_trace(p,lambda t:t['state_sample_time_s'].__setitem__(0,t['state_sample_time_s'][0]-.001));rebind_trace(p)
def edit_names(t):
 sj=json.loads(t['state_json'][0]);sj['arms']['right']['source_names'].reverse();t['state_json'][0]=json.dumps(sj)
p=clone('names_permuted_without_values');edit_trace(p,edit_names);rebind_trace(p)
def edit_mapping(t):
 sj=json.loads(t['state_json'][0]);sj['arms']['right']['mapping']['shoulder_pan']='right_gripper.pos';t['state_json'][0]=json.dumps(sj)
p=clone('mapping_wrong');edit_trace(p,edit_mapping);rebind_trace(p)
for p in sorted(D.iterdir()):
 r['cases'][p.name]=check_dataset(p).as_dict()
 run=subprocess.run([sys.executable,str(S/'scripts/m3_dataset_check.py'),'--root',str(p),'--fps','20'],capture_output=True,text=True,encoding='utf-8',timeout=30)
 r['CLI'][p.name]={'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr}
for n in r['chains']:
 assert r['cases'][n]['passed'] and r['CLI'][n]['exit_code']==0,n
 assert r['chains'][n]['accepted_count']==4 and r['chains'][n]['PNG_count']==12
 assert not r['chains'][n]['state_time_mismatches']
for n in set(r['cases'])-set(r['chains']):
 assert r['cases'][n]['failures']==['capture_trace_state_provenance'] and r['CLI'][n]['exit_code']==1,(n,r['cases'][n]['failures'])
assert len(r['chains']['reversed_right_joint_names']['state_name_mismatches'])==4
assert not r['chains']['baseline']['state_name_mismatches']
r['assertions_passed']=True
(W/'software_round025_independent_results.json').write_text(json.dumps(safe(r),indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'passed':{k:v['passed'] for k,v in r['cases'].items()},'CLI':{k:v['exit_code'] for k,v in r['CLI'].items()},'gate_probes':r['chains']['baseline']['gate_probes'],'reversed_first_state':r['chains']['reversed_right_joint_names']['offered'][0]['state']},indent=2))
