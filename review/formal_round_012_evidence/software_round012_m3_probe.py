"""Finite independent M3 boundary checks. Fake sources and tiny synthetic parquet only."""
import dataclasses,importlib.util,json,math,pathlib,subprocess,sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round012_snapshot';sys.path.insert(0,str(S/'src'))
from nexarm_transfer.capture import CaptureManager,Frame
from nexarm_transfer.dataset_check import check_dataset
from nexarm_transfer.fake_bus import FakeClock

MODE={'width':640,'height':480,'fps':20,'pixel_format':'rgb8'}
class Source:
    is_fake=True
    def __init__(self,role='camera',fail_open=False):
        self.role=role;self.identity='review-'+role;self.q=[];self.calls=[];self.opened=False;self.fail_open=fail_open
    def enumerate_modes(self):return [dict(MODE)]
    def open(self,mode):
        self.calls.append('open')
        if self.fail_open:raise OSError('injected open failure')
        self.opened=True
    def close(self):self.calls.append('close');self.opened=False
    def read(self):
        if not self.opened:raise OSError('read closed')
        return self.q.pop(0) if self.q else None

def choice(role,modes):return modes[0]
def rig():
    c=FakeClock();b=Source();m=CaptureManager([b],{'solo':['camera']},clock=c,wall_clock=lambda:1000.)
    m.open_all(choice);return m,b,c
def safe(v):
    if dataclasses.is_dataclass(v):return safe(dataclasses.asdict(v))
    if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [safe(x) for x in v]
    if isinstance(v,float) and not math.isfinite(v):return repr(v)
    return v
def attempt(fn):
    try:return {'returned':safe(fn())}
    except Exception as e:return {'exception':type(e).__name__,'message':str(e)}

R={'scope':__doc__,'capture':{}}
for label,stamp in [('normal',100.01),('backwards',99.),('future',1000.),('nan',float('nan'))]:
    m,b,c=rig();b.q=[Frame(0,'first',100.,100.)];m.poll();c.advance(.01)
    b.q=[Frame(1,'second-'+label,99.,stamp)];m.poll();sel=m.select_for_tick(c(),.05,.01)
    R['capture']['driver_stamp_'+label]={'selection':safe(sel),'events':m.events}
for label in ['clock_nan','state_time_nan','skew_limit_nan']:
    m,b,c=rig();b.q=[Frame(0,'valid',100.,100.)];m.poll()
    if label=='clock_nan':c.t=float('nan')
    st=float('nan') if label=='state_time_nan' else 0. if label=='skew_limit_nan' else 100.
    lim=float('nan') if label=='skew_limit_nan' else .01
    R['capture'][label]=attempt(lambda:m.select_for_tick(st,.05,lim))
m,b,c=rig();b.q=[Frame(10,'old-session',100.,100.)];m.poll();m.close_all()
closed=attempt(lambda:m.select_for_tick(100.,.05,.01));m.open_all(choice);c.advance(.01)
b.q=[Frame(0,'new-session',100.01,100.01)];poll=attempt(m.poll);selected=attempt(lambda:m.select_for_tick(c(),.05,.05))
R['capture']['close_reopen']={'closed_selection':closed,'new_poll':poll,'after_reopen_selection':selected,'events':m.events,'sources_open':b.opened}
c=FakeClock();left,right=Source('left'),Source('right',True)
m=CaptureManager([left,right],{'left':['left'],'right':['right']},clock=c,wall_clock=lambda:1000.)
op=attempt(lambda:m.open_all(choice))
R['capture']['partial_open_failure']={'open_result':op,'manager_opened':m.opened,'left_open':left.opened,'right_open':right.opened,'left_calls':left.calls,'right_calls':right.calls}

# Use the submitted tiny fixture writer only to establish a known accepted
# baseline, then independently mutate the on-disk parquet / JSON.
spec=importlib.util.spec_from_file_location('review_fixture',S/'tests/test_dataset_check.py');fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
D=W/'software_round012_dataset_cases';assert not D.exists();D.mkdir()
def case(name,mutate=None):
    d=fixture.build(D/name)
    if mutate:mutate(d)
    try:
        rep=check_dataset(d).as_dict()
        return {'passed':rep['passed'],'failures':rep['failures'],'checks':rep['checks'],'metrics':rep['metrics'],'notes':rep['notes']}
    except Exception as e:return {'exception':type(e).__name__,'message':str(e)}
def alter_rows(d,fn):
    path=d/'data/chunk-000/file-000.parquet';rows=pq.read_table(path).to_pydict();fn(rows);pq.write_table(pa.table(rows),path)
def bad_stamp(d,value):alter_rows(d,lambda rows:rows['timestamp'].__setitem__(5,value))
def bad_std(d):
    path=d/'meta/stats.json';s=json.loads(path.read_text());
    for k in ['observation.state','action']:s[k]['std']=[None]*12
    path.write_text(json.dumps(s),encoding='utf-8')
def reorder_episodes(d):
    def fn(rows):
        order=list(range(10,20))+list(range(0,10))+list(range(20,40))
        for k,v in rows.items():rows[k]=[v[i] for i in order]
        rows['index']=list(range(40))
    alter_rows(d,fn)
def coincident_stats(d):
    path=d/'data/chunk-000/file-000.parquet';rows=pq.read_table(path).to_pydict()
    for k in ['observation.state','action']:
        base=rows[k][:10];rows[k]=base*4
    pq.write_table(pa.table(rows),path)
    path=d/'meta/stats.json';stats=json.loads(path.read_text())
    for k in ['observation.state','action']:
        arr=np.asarray(rows[k][:30]);stats[k].update(mean=arr.mean(0).tolist(),std=arr.std(0).tolist(),min=arr.min(0).tolist(),max=arr.max(0).tolist())
    path.write_text(json.dumps(stats),encoding='utf-8')
R['dataset']={
    'baseline':case('baseline'),
    'timestamp_nan':case('timestamp_nan',lambda d:bad_stamp(d,float('nan'))),
    'timestamp_null':case('timestamp_null',lambda d:bad_stamp(d,None)),
    'ordinary_time_jump_control':case('ordinary_time_jump_control',lambda d:bad_stamp(d,.28)),
    'stats_null_std':case('stats_null_std',bad_std),
    'episode_storage_offsets_wrong':case('episode_storage_offsets_wrong',reorder_episodes),
    'indistinguishable_stats':case('indistinguishable_stats',coincident_stats),
}
R['cli']={}
for name in ['timestamp_nan','stats_null_std','episode_storage_offsets_wrong']:
    result=subprocess.run([sys.executable,str(S/'scripts/m3_dataset_check.py'),'--root',str(D/name),'--fps','20'],capture_output=True,text=True,encoding='utf-8',timeout=20)
    R['cli'][name]={'exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr}
assert R['dataset']['baseline']['passed'] and not R['dataset']['ordinary_time_jump_control']['passed']
assert all(R['dataset'][k]['passed'] for k in ['timestamp_nan','timestamp_null','stats_null_std','episode_storage_offsets_wrong'])
assert all(v['exit_code']==0 for v in R['cli'].values())
R=safe(R)
(W/'software_round012_m3_results.json').write_text(json.dumps(R,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'capture_driver_stamp_complete':{k:v['selection']['complete'] for k,v in R['capture'].items() if k.startswith('driver_stamp')},
    'bad_numeric_complete':{k:R['capture'][k].get('returned',{}).get('complete') for k in ['clock_nan','state_time_nan','skew_limit_nan']},
    'closed_complete':R['capture']['close_reopen']['closed_selection']['returned']['complete'],
    'reopened_selected_seq':R['capture']['close_reopen']['after_reopen_selection']['returned']['sources']['camera']['seq'],
    'partial_open':R['capture']['partial_open_failure'],
    'dataset_passed':{k:v.get('passed') for k,v in R['dataset'].items()},'cli_exit':{k:v['exit_code'] for k,v in R['cli'].items()}},indent=2))
