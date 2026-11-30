"""Finite offline Round27 targeted FR26 closure review using independent fake schedules, real frozen reader, and explicit boundary oracles."""
import dataclasses,hashlib,json,math,os,pathlib,shutil,subprocess,sys
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round027_snapshot';D=W/'software_round027_capture_cases'
assert not D.exists();D.mkdir()
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_CACHE='work/c27r',PYTHONDONTWRITEBYTECODE='1')
os.environ['PYTHONPATH']=str(S/'src')+os.pathsep+str(S/'vendor/lerobot-nexarm/src')
sys.path[:0]=[str(S/'src'),str(S/'vendor/lerobot-nexarm/src')]
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from nexarm_transfer.capture import CaptureManager,FakeFrameSource,ScheduledFrame
from nexarm_transfer.fake_bus import FakeClock,FakeFrameBus,good_frame
from nexarm_transfer.guarded_follower import GuardedFollower
from nexarm_transfer.command_guard import JointLimits
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.bundle_recorder import EpisodeRecorder,TRACE_REL_PATH,SEGMENTS_REL_PATH,synthetic_image
from nexarm_transfer.dataset_check import check_dataset
from nexarm_transfer.reader_load import reader_load_check
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ROLES=('zed_left','zed_right','wrist_left','wrist_right');CAM={k:'observation.images.'+k for k in ['zed_left','wrist_left','wrist_right']}
MODE={'width':32,'height':24,'fps':20,'pixel_format':'rgb8'};GROUPS={'zed':['zed_left','zed_right'],'wl':['wrist_left'],'wr':['wrist_right']}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe(v):
 if isinstance(v,float) and not math.isfinite(v):return repr(v)
 if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [safe(x) for x in v]
 return v
def build(path,nan_tolerances=False,policy_args=None):
 clock=FakeClock(99.9);sources=[];offered=[];accepted=[]
 for role in ROLES:
  ident='independent-'+role
  sched=[ScheduledFrame(start+i/20,i,start+i/20,payload=synthetic_image(ident,i)) for start,n in [(100.,10),(200.,3)] for i in range(n)
   if not(role=='wrist_left' and start==100. and 2<=i<=7)]
  sources.append(FakeFrameSource(ident,role,[MODE],sched,clock))
 cm=CaptureManager(sources,GROUPS,clock=clock,wall_clock=lambda:1000.)
 buses={};arms={}
 for ai,arm in enumerate(['left','right']):
  buses[arm]=FakeFrameBus([good_frame(tuple(1200+400*ai+20*j+i for j in range(6))) for i in range(13)])
  arms[arm]=GuardedFollower(buses[arm],JOINT_NAMES,[JointLimits(n) for n in JOINT_NAMES],clock=clock);arms[arm].connect()
 kw={'segment_gap_tol_s':float('nan'),'tick_jitter_tol_s':float('nan')} if nan_tolerances else {}
 kw.update(policy_args or {})
 rec=EpisodeRecorder(path,20,CAM,ROLES,.06,task='independent synthetic task A',**kw)
 for ep,(start,n) in enumerate([(100.,10),(200.,3)]):
  clock.t=start-.1;cm.open_all(lambda role,modes:modes[0]);rec.start_episode()
  for i in range(n):
   tick=start+i/20+.02
   clock.t=tick-.008;left=arms['left'].read_state()
   clock.t=tick-.003;right=arms['right'].read_state()
   clock.t=tick;cm.poll();b=cm.select_for_tick(tick-.005,.06,.05)
   state=[float(j.value) for s in [left,right] for j in s.joints]
   action=[float(1500+ep*400+i*10+j) for j in range(12)]
   before=len(list(path.rglob('*.png'))) if path.exists() else 0
   ok,why=rec.record_tick(b,action=action,state_samples={'left':left,'right':right})
   e={'capture_episode':ep,'tick_index':i,'time':tick,'complete':b['complete'],'accepted':ok,'reasons':why,'state':state,'action':action,'capture_session':b['session_id']}
   offered.append(e)
   if ok:
    e['image_hashes']={CAM[role]:hashlib.sha256(b['sources'][role]['frame'].payload.tobytes()).hexdigest() for role in CAM}
    accepted.append(e)
   else:assert len(list(path.rglob('*.png')))==before
  rec.end_episode();cm.close_all()
 rec.finalize([0])
 rows=pq.read_table(path/'data/chunk-000/file-000.parquet').to_pydict();tr=pq.read_table(path/TRACE_REL_PATH).to_pydict()
 assert len(accepted)==7 and len([e for e in offered if not e['accepted']])==6
 assert len(rows['index'])==7
 for i,e in enumerate(accepted):
  assert rows['observation.state'][i]==e['state'] and rows['action'][i]==e['action'] and tr['tick_now_s'][i]==e['time']
 ds=LeRobotDataset('local/reviewer_round027',root=path,download_videos=False,delta_timestamps={'action':[i/20 for i in range(5)]})
 chunks=[];pixel_exact=0
 for i in range(len(ds)):
  item=ds[i];assert item['observation.state'].tolist()==accepted[i]['state']
  for key in CAM.values():
   pixels=(item[key].permute(1,2,0).numpy()*255).round().astype(np.uint8)
   assert hashlib.sha256(pixels.tobytes()).hexdigest()==accepted[i]['image_hashes'][key];pixel_exact+=1
  src=[]
  for ac in item['action'].tolist():
   idx=next(j for j,e in enumerate(accepted) if e['action']==ac);src.append(idx)
  pads=item['action_is_pad'].tolist()
  chunks.append({'index':i,'source_indices':src,'is_pad':pads,'source_owned_times':[accepted[j]['time'] for j in src]})
 if not nan_tolerances:
  explicit_groups=[(0,2),(2,4),(4,7)]
  for start,end in explicit_groups:
   for i in range(start,end):
    assert chunks[i]['source_indices']==[min(i+j,end-1) for j in range(5)]
    assert chunks[i]['is_pad']==[i+j>=end for j in range(5)]
  stats=json.loads((path/'meta/stats.json').read_text())
  for key in ['observation.state','action']:
   arr=np.asarray(rows[key][:4],dtype=np.float64)
   assert np.array_equal(np.asarray(stats[key]['mean']),arr.mean(0))
   assert np.array_equal(np.asarray(stats[key]['std']),arr.std(0))
 return {'offered':offered,'accepted':accepted,'segments':json.loads((path/SEGMENTS_REL_PATH).read_text()),'chunks':chunks,'pixel_exact':pixel_exact,
  'reader_source':sys.modules['lerobot'].__file__,'padded_positions':sum(sum(x['is_pad']) for x in chunks),'bus_write_count':sum(len(b.written) for b in buses.values())}
def clone(n):p=D/n;shutil.copytree(D/'baseline',p);return p
def rebind_metadata(p):
 rp=p/'meta/nexarm_stats_record.json';record=json.loads(rp.read_text())
 for ent in record['metadata_files']:ent['sha256']=sha(p/ent['path'])
 rp.write_text(json.dumps(record),encoding='utf-8')
r={'scope':__doc__,'chains':{},'construction_controls':[],'dataset_checks':{},'reader_checks':{},'CLI':{}}
for label,gap,jitter in [('both_nan',float('nan'),float('nan')),('gap_inf',float('inf'),.01),('gap_equal_period',.05,.01),('jitter_equal_half_period',.02,.025)]:
 try:
  EpisodeRecorder(D/'constructor_invalid',20,CAM,ROLES,.06,segment_gap_tol_s=gap,tick_jitter_tol_s=jitter)
  raise AssertionError('invalid constructor accepted: '+label)
 except ValueError as e:r['construction_controls'].append({'label':label,'rejected':True,'error':str(e),'no_output_created':not(D/'constructor_invalid').exists()})
for n,kw in [('baseline',{}),('finite_custom_policy',{'policy_args':{'segment_gap_tol_s':.02,'tick_jitter_tol_s':.01}})]:r['chains'][n]=build(D/n,**kw)
def policy_edit(p,changes):
 ip=p/'meta/info.json';info=json.loads(ip.read_text());info['nexarm_rehearsal']['segmentation'].update(changes);ip.write_text(json.dumps(info),encoding='utf-8')
 sp=p/SEGMENTS_REL_PATH;seg=json.loads(sp.read_text());seg['policy'].update(changes);sp.write_text(json.dumps(seg),encoding='utf-8');rebind_metadata(p)
p=clone('nan_policy_on_disk');policy_edit(p,{'segment_gap_tol_s':float('nan'),'tick_jitter_tol_s':float('nan')})
p=clone('period_mismatch');policy_edit(p,{'period_s':.1})
p=clone('task_metadata_disagrees');pd.DataFrame({'task_index':[0]},index=pd.Index(['DIFFERENT synthetic task B'],name='task')).to_parquet(p/'meta/tasks.parquet');rebind_metadata(p)
p=clone('task_declaration_missing');ip=p/'meta/info.json';info=json.loads(ip.read_text());info['nexarm_rehearsal'].pop('task');ip.write_text(json.dumps(info),encoding='utf-8');rebind_metadata(p)
# Merge all layers of the first capture's two segments while keeping original source tick times and finite policy.
# Recompute the self-declared stats record so only temporal semantics, not stale file hashes, decide the result.
p=clone('merged_break_valid_policy')
dp=p/'data/chunk-000/file-000.parquet';dt=pq.read_table(dp);d=dt.to_pydict()
tp=p/TRACE_REL_PATH;tt=pq.read_table(tp);tr=tt.to_pydict()
for i in range(7):
 ep=0 if i<4 else 1;fi=i if i<4 else i-4
 d['episode_index'][i]=ep;d['frame_index'][i]=fi;d['timestamp'][i]=float(np.float32(fi/20))
 tr['episode_index'][i]=ep;tr['frame_index'][i]=fi;tr['segment_index'][i]=0
pq.write_table(pa.table(d,schema=dt.schema),dp);pq.write_table(pa.table(tr,schema=tt.schema),tp)
ep_path=p/'meta/episodes/chunk-000/file-000.parquet';et=pq.read_table(ep_path);ed=et.to_pydict();ne={k:[v[0],v[2]] for k,v in ed.items()}
ne['episode_index']=[0,1];ne['length']=[4,3];ne['dataset_from_index']=[0,4];ne['dataset_to_index']=[4,7]
pq.write_table(pa.table(ne,schema=et.schema),ep_path)
sp=p/SEGMENTS_REL_PATH;sg=json.loads(sp.read_text());s0,s1,s2=sg['segments'];s0.update(row_to=4,n_rows=4,capture_rows=[0,4],tick_end_s=s1['tick_end_s']);s2['lerobot_episode']=1;sg['segments']=[s0,s2]
sg['capture_episodes'][0].update(lerobot_episodes=[0],n_segments=1);sg['capture_episodes'][1].update(lerobot_episodes=[1],n_segments=1);sg['train_lerobot_episodes']=[0];sp.write_text(json.dumps(sg),encoding='utf-8')
ip=p/'meta/info.json';info=json.loads(ip.read_text());info['total_episodes']=2;info['splits']={'train':'0:1','val':'1:2'};ip.write_text(json.dumps(info),encoding='utf-8')
spl=p/'meta/nexarm_splits.json';sd=json.loads(spl.read_text());sd['sessions']={'0':sd['sessions']['0'],'1':sd['sessions']['2']};spl.write_text(json.dumps(sd),encoding='utf-8')
from nexarm_transfer.stats_record import write_stats_record
write_stats_record(p,[0],'train','nexarm_transfer.bundle_recorder.EpisodeRecorder',S/'src/nexarm_transfer/bundle_recorder.py',{'review_negative_control':'merged_break_valid_policy'})
for p in sorted(D.iterdir()):
 r['dataset_checks'][p.name]=check_dataset(p).as_dict();r['reader_checks'][p.name]=reader_load_check(p,chunk=5)
 for kind,script,args in [('dataset','m3_dataset_check.py',['--fps','20']),('reader','m3_reader_load_check.py',['--chunk','5'])]:
  run=subprocess.run([sys.executable,str(S/'scripts'/script),'--root',str(p),*args],capture_output=True,text=True,encoding='utf-8',timeout=90)
  r['CLI'][p.name+'_'+kind]={'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr}
for n in r['chains']:
 assert r['dataset_checks'][n]['passed'] and r['reader_checks'][n]['passed'] and r['CLI'][n+'_dataset']['exit_code']==0 and r['CLI'][n+'_reader']['exit_code']==0,n
for n in set(r['dataset_checks'])-set(r['chains']):
 assert not r['dataset_checks'][n]['passed'] and not r['reader_checks'][n]['passed'] and r['CLI'][n+'_dataset']['exit_code']==1 and r['CLI'][n+'_reader']['exit_code']==1,n
 assert r['dataset_checks'][n]['checks']['stats_record_metadata_files_bound'],n
for n in ['nan_policy_on_disk','period_mismatch']:
 assert not r['dataset_checks'][n]['checks']['capture_trace_segments_consistent'] and not r['reader_checks'][n]['checks']['segment_policy_valid']
assert not r['reader_checks']['merged_break_valid_policy']['checks']['segments_match_policy']
assert any('segments_not_reproducible_from_policy' in x for x in r['dataset_checks']['merged_break_valid_policy']['metrics']['capture_trace_segment_problems'])
for n in ['task_metadata_disagrees','task_declaration_missing']:
 assert not r['dataset_checks'][n]['checks']['capture_trace_task_consistent'] and not r['reader_checks'][n]['checks']['task_declaration_consistent']
r['assertions_passed']=True
(W/'software_round027_independent_results.json').write_text(json.dumps(safe(r),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'dataset_passed':{k:v['passed'] for k,v in r['dataset_checks'].items()},'reader_passed':{k:v['passed'] for k,v in r['reader_checks'].items()},'CLI':{k:v['exit_code'] for k,v in r['CLI'].items()},'constructors':r['construction_controls']},indent=2))
