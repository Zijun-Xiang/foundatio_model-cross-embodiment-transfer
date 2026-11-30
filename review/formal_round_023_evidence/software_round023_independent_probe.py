"""Finite metadata-only capture rehearsal review; real CaptureManager with independent fake schedule and deterministic vectors."""
import dataclasses,json,math,pathlib,shutil,subprocess,sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round023_snapshot';D=W/'software_round023_capture_cases_v2'
assert not D.exists();D.mkdir();sys.path.insert(0,str(S/'src'))
from nexarm_transfer.capture import CaptureManager,FakeFrameSource,ScheduledFrame
from nexarm_transfer.fake_bus import FakeClock
from nexarm_transfer.bundle_recorder import EpisodeRecorder,TRACE_REL_PATH,REJECTIONS_REL_PATH,row_sha256
from nexarm_transfer.dataset_check import check_dataset
ROLES=('zed_left','zed_right','wrist_left','wrist_right')
CAM={k:'observation.images.'+k for k in ['zed_left','wrist_left','wrist_right']}
GROUPS={'zed':['zed_left','zed_right'],'wl':['wrist_left'],'wr':['wrist_right']}
MODE={'width':640,'height':480,'fps':20,'pixel_format':'rgb8'}
def safe(v):
    if isinstance(v,float) and not math.isfinite(v):return repr(v)
    if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe(x) for x in v]
    return v
def build(path,stall=False):
    clock=FakeClock(99.9);src=[];offered=[];accepted=[]
    for role in ROLES:
        sched=[ScheduledFrame(start+i/20,i,start+i/20,payload=None) for start in [100.,200.] for i in range(12)
               if not (stall and role=='wrist_left' and start==100. and 4<=i<=9)]
        src.append(FakeFrameSource('independent-'+role,role,[MODE],sched,clock))
    cm=CaptureManager(src,GROUPS,clock=clock,wall_clock=lambda:1000.)
    rec=EpisodeRecorder(path,20,CAM,ROLES,.06)
    for ep,start in enumerate([100.,200.]):
        clock.t=start-.1;cm.open_all(lambda role,modes:modes[0]);rec.start_episode()
        for i in range(12):
            clock.t=start+i/20+.02;cm.poll();bundle=cm.select_for_tick(clock.t-.005,.06,.05)
            state=np.asarray([1000+100*ep+10*j+i for j in range(12)],dtype=np.float64)
            action=state+5
            ok,why=rec.record_tick(bundle,state,action,clock.t-.005)
            entry={'episode':ep,'offered_index':i,'clock':clock.t,'bundle_complete':bundle['complete'],'accepted':ok,'reasons':why,
                   'state':state.tolist(),'action':action.tolist(),'bundle_session':bundle['session_id']}
            offered.append(entry)
            if ok:
                entry['frames']={k:dataclasses.asdict(v['frame']) for k,v in bundle['sources'].items()};accepted.append(entry)
        rec.end_episode();cm.close_all()
    rec.finalize([0]);tr=pq.read_table(path/TRACE_REL_PATH).to_pydict();rows=pq.read_table(path/'data/chunk-000/file-000.parquet').to_pydict()
    assert len(accepted)==len(rows['index'])==len(tr['index'])
    for i,e in enumerate(accepted):
        assert e['state']==rows['observation.state'][i] and e['action']==rows['action'][i]
        assert row_sha256(e['state'],e['action'])==tr['row_sha256'][i] and tr['session_id'][i]==e['bundle_session'] and tr['tick_now_s'][i]==e['clock']
        cams=json.loads(tr['cameras_json'][i])
        for role in ROLES:
            fr=e['frames'][role];assert cams[role]['identity']==fr['identity'] and cams[role]['seq']==fr['seq'] and cams[role]['host_monotonic_s']==fr['host_monotonic_s']
    return {'offered':offered,'accepted_count':len(accepted),'rejected_count':sum(not e['accepted'] for e in offered),
            'every_accepted_row_and_camera_reference_matches_offered_bundle':True,
            'actual_max_gap_s':max(float(np.diff([e['clock'] for e in accepted if e['episode']==ep]).max()) for ep in [0,1]),
            'stored_max_timestamp_step_s':max(float(np.diff([t for t,e in zip(rows['timestamp'],rows['episode_index']) if e==ep]).max()) for ep in [0,1]),
            'images_stored':False,'state_action_origin':'deterministic reviewer vectors, not GuardedFollower'}
def clone(n):p=D/n;shutil.copytree(D/'baseline',p);return p
def edit_trace(p,fn):
    t=pq.read_table(p/TRACE_REL_PATH);v=t.to_pydict();fn(v);pq.write_table(pa.table(v,schema=t.schema),p/TRACE_REL_PATH)
r={'scope':__doc__,'baseline_chain':build(D/'baseline'),'stalled_chain':build(D/'stalled',stall=True),'cases':{},'CLI':{}}
p=clone('declared_trace_deleted');(p/TRACE_REL_PATH).unlink()
p=clone('camera_stamp_inconsistent')
def wrong_stamp(t):
    cams=json.loads(t['cameras_json'][0]);cams['zed_left']['host_monotonic_s']=1.;t['cameras_json'][0]=json.dumps(cams)
edit_trace(p,wrong_stamp)
p=clone('state_sample_nan');edit_trace(p,lambda t:t['state_sample_time_s'].__setitem__(0,float('nan')))
p=clone('stale_declared_age_control')
def stale(t):
    cams=json.loads(t['cameras_json'][0]);cams['zed_left']['age_s']=99.02;t['cameras_json'][0]=json.dumps(cams)
edit_trace(p,stale)
p=clone('ledger_deleted_control');(p/REJECTIONS_REL_PATH).unlink()
p=clone('data_tamper_control');f=p/'data/chunk-000/file-000.parquet';t=pq.read_table(f);v=t.to_pydict();v['action'][0][0]+=1.;pq.write_table(pa.table(v,schema=t.schema),f)
for p in sorted(D.iterdir()):
    if p.is_dir():r['cases'][p.name]=check_dataset(p).as_dict()
legacy=W/'software_round021_record_cases/baseline';r['legacy_no_rehearsal']=check_dataset(legacy).as_dict()
for name in ['baseline','declared_trace_deleted','camera_stamp_inconsistent','state_sample_nan','stale_declared_age_control','ledger_deleted_control']:
    p=subprocess.run([sys.executable,str(S/'scripts/m3_dataset_check.py'),'--root',str(D/name),'--fps','20'],capture_output=True,text=True,encoding='utf-8',timeout=30)
    r['CLI'][name]={'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
assert r['cases']['baseline']['passed'] and r['cases']['stalled']['passed'] and r['legacy_no_rehearsal']['passed']
assert r['stalled_chain']['rejected_count']==6 and all(not e['bundle_complete'] for e in r['stalled_chain']['offered'] if not e['accepted'])
for n in ['declared_trace_deleted','camera_stamp_inconsistent','state_sample_nan']:
    assert r['cases'][n]['passed'] and r['CLI'][n]['exit_code']==0
for n in ['stale_declared_age_control','ledger_deleted_control','data_tamper_control']:assert not r['cases'][n]['passed']
r['assertions_passed']=True
(W/'software_round023_independent_results.json').write_text(json.dumps(safe(r),indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'passed':{k:v['passed'] for k,v in r['cases'].items()},'CLI':{k:v['exit_code'] for k,v in r['CLI'].items()},
 'baseline_rows':r['baseline_chain']['accepted_count'],'stall_rejected':r['stalled_chain']['rejected_count'],
 'stall_actual_max_gap':r['stalled_chain']['actual_max_gap_s'],'stored_max_step':r['stalled_chain']['stored_max_timestamp_step_s']},indent=2))
