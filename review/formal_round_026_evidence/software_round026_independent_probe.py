"""Finite offline Round26 review using independent fake schedules, real frozen reader, and explicit boundary oracles."""
import dataclasses,hashlib,json,math,os,pathlib,shutil,subprocess,sys
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round026_snapshot';D=W/'software_round026_capture_cases'
assert not D.exists();D.mkdir()
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_CACHE='work/c26r',PYTHONDONTWRITEBYTECODE='1')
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
def build(path,nan_tolerances=False):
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
 ds=LeRobotDataset('local/reviewer_round026',root=path,download_videos=False,delta_timestamps={'action':[i/20 for i in range(5)]})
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
r={'scope':__doc__,'chains':{},'dataset_checks':{},'reader_checks':{},'CLI':{}}
for n,bad in [('baseline',False),('nan_tolerances',True)]:r['chains'][n]=build(D/n,nan_tolerances=bad)
p=clone('task_metadata_disagrees')
pd.DataFrame({'task_index':[0]},index=pd.Index(['DIFFERENT synthetic task B'],name='task')).to_parquet(p/'meta/tasks.parquet');rebind_metadata(p)
p=clone('split_cuts_session')
info=json.loads((p/'meta/info.json').read_text());info['splits']={'train':'0:1','val':'1:3'};(p/'meta/info.json').write_text(json.dumps(info),encoding='utf-8');rebind_metadata(p)
p=clone('gap_before_wrong')
sp=p/SEGMENTS_REL_PATH;segs=json.loads(sp.read_text());segs['segments'][1]['gap_before_s']=.05;sp.write_text(json.dumps(segs),encoding='utf-8');rebind_metadata(p)
for p in sorted(D.iterdir()):
 r['dataset_checks'][p.name]=check_dataset(p).as_dict()
 if p.name not in ['split_cuts_session','gap_before_wrong']:r['reader_checks'][p.name]=reader_load_check(p,chunk=5)
 for kind,script,args in [('dataset','m3_dataset_check.py',['--fps','20']),('reader','m3_reader_load_check.py',['--chunk','5'])]:
  if kind=='reader' and p.name in ['split_cuts_session','gap_before_wrong']:continue
  run=subprocess.run([sys.executable,str(S/'scripts'/script),'--root',str(p),*args],capture_output=True,text=True,encoding='utf-8',timeout=90)
  r['CLI'][p.name+'_'+kind]={'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr}
r['author_artifact_dataset']=check_dataset(S/'outputs/m3/rehearsal_round26').as_dict()
r['author_artifact_reader']=reader_load_check(S/'outputs/m3/rehearsal_round26',chunk=10)
assert r['author_artifact_dataset']['passed'] and r['author_artifact_reader']['passed']
for n in ['baseline','nan_tolerances','task_metadata_disagrees']:
 assert r['dataset_checks'][n]['passed'] and r['reader_checks'][n]['passed'],n
 assert r['CLI'][n+'_dataset']['exit_code']==0 and r['CLI'][n+'_reader']['exit_code']==0,n
assert not r['dataset_checks']['split_cuts_session']['checks']['no_session_spans_two_splits']
assert not r['dataset_checks']['gap_before_wrong']['checks']['capture_trace_segments_consistent']
assert len(r['chains']['baseline']['segments']['segments'])==3 and len(r['chains']['nan_tolerances']['segments']['segments'])==2
assert r['chains']['nan_tolerances']['chunks'][0]['is_pad'][:4]==[False]*4
r['assertions_passed']=True
(W/'software_round026_independent_results.json').write_text(json.dumps(safe(r),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'dataset_passed':{k:v['passed'] for k,v in r['dataset_checks'].items()},'reader_passed':{k:v['passed'] for k,v in r['reader_checks'].items()},
 'CLI':{k:v['exit_code'] for k,v in r['CLI'].items()},'normal_pad_positions':r['chains']['baseline']['padded_positions'],'nan_first_chunk':r['chains']['nan_tolerances']['chunks'][0],
 'wrong_task_delivered':r['reader_checks']['task_metadata_disagrees']['sample_item']['task'],'author_reader_metrics':r['author_artifact_reader']['metrics']},indent=2))
