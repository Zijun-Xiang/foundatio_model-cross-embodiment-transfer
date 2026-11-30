"""Finite Round18 old-counterexample replay plus receive/session boundaries; strict fake sources only."""
import dataclasses,json,math,pathlib,subprocess,sys
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round018_snapshot';sys.path.insert(0,str(S/'src'))
from nexarm_transfer.capture import CaptureManager,Frame
from nexarm_transfer.dataset_check import check_dataset
from nexarm_transfer.fake_bus import FakeClock
MODE={'width':640,'height':480,'fps':20,'pixel_format':'rgb8'}
def safe(v):
    if dataclasses.is_dataclass(v):return safe(dataclasses.asdict(v))
    if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe(x) for x in v]
    if isinstance(v,float) and not math.isfinite(v):return repr(v)
    return v
def attempt(fn):
    try:return {'returned':safe(fn())}
    except Exception as e:return {'exception':type(e).__name__,'message':str(e)}
class Source:
    is_fake=True
    def __init__(self,role='camera'):
        self.role=role;self.identity='review-'+role;self.q=[];self.calls=[];self.opened=False;self.open_error=None;self.close_error=None;self.read_hook=None
    def enumerate_modes(self):self.calls.append('enumerate');return [dict(MODE)]
    def open(self,mode):
        self.calls.append('open');self.opened=True
        if self.open_error is not None:e,self.open_error=self.open_error,None;raise e
    def close(self):
        self.calls.append('close')
        if self.close_error is not None:e,self.close_error=self.close_error,None;raise e
        self.opened=False
    def read(self):
        if not self.opened:raise OSError('read closed')
        fr=self.q.pop(0) if self.q else None
        if self.read_hook is not None:
            hook,self.read_hook=self.read_hook,None;hook()
        return fr
def choice(role,modes):return modes[0]
def rig(start=100.):
    c=FakeClock();c.t=start;s=Source();m=CaptureManager([s],{'solo':['camera']},clock=c,wall_clock=lambda:1000.);m.open_all(choice);return m,s,c
r={'scope':__doc__,'old_counterexamples':{},'capture_boundaries':{},'dataset':{},'cli':{}}
for name,stamp in [('normal',100.01),('backwards',99.),('future',1000.),('nan',float('nan'))]:
    m,s,c=rig();s.q=[Frame(0,'first',100.,100.)];m.poll();c.advance(.01);s.q=[Frame(1,'second',100.01,stamp)];pol=attempt(m.poll)
    sel=attempt(lambda:m.select_for_tick(c(),.05,.01));r['old_counterexamples']['stamp_'+name]={'poll':pol,'selection':sel,'events':m.events}
for label in ['clock_nan','state_time_nan','skew_limit_nan']:
    m,s,c=rig();s.q=[Frame(0,'valid',100.,100.)];m.poll()
    if label=='clock_nan':c.t=float('nan')
    state=float('nan') if label=='state_time_nan' else 0. if label=='skew_limit_nan' else 100.
    limit=float('nan') if label=='skew_limit_nan' else .01
    r['old_counterexamples'][label]=attempt(lambda:m.select_for_tick(state,.05,limit))
m,s,c=rig();s.q=[Frame(10,'old',100.,100.)];m.poll();closed=m.close_all();closed_sel=attempt(lambda:m.select_for_tick(c(),.05));m.open_all(choice);c.advance(.01);s.q=[Frame(0,'new',100.01,100.01)];m.poll()
r['old_counterexamples']['close_reopen']={'close':closed,'closed_selection':closed_sel,'new_selection':safe(m.select_for_tick(c(),.05))}
c=FakeClock();left,right=Source('left'),Source('right');right.open_error=OSError('after open effect');left.close_error=OSError('before close effect')
m=CaptureManager([left,right],{'l':['left'],'r':['right']},clock=c,wall_clock=lambda:1000.)
opened=attempt(lambda:m.open_all(choice));pending=dict(m.unclosed);blocked=attempt(lambda:m.open_all(choice));retry=attempt(m.close_all)
r['old_counterexamples']['rollback_retry']={'open':opened,'pending':pending,'reopen':blocked,'retry':retry,'left_open':left.opened,'right_open':right.opened,'left_calls':left.calls,'right_calls':right.calls}

# No fresh frame is manufactured here: a valid driver stamp at99 is already
# 1s old when read at100, then rollback before the first select is missed.
for rollback in [False,True]:
    m,s,c=rig(98.);c.t=100.;s.q=[Frame(0,'old-at-receive',99.,99.)];m.poll()
    if rollback:c.t=99.01
    r['capture_boundaries']['rollback' if rollback else 'no_rollback_control']={'selection':attempt(lambda:m.select_for_tick(c(),.05,.05)),'events':m.events}
# A source need not clear its queue on close/open under the current Protocol.
# Its explicit driver stamp proves the queued frame precedes the new session.
m,s,c=rig();old_sid=m.session_id;s.q=[Frame(0,'queued-in-old-session',100.,100.)];m.close_all();c.advance(.01);m.open_all(choice);opened_at=c();m.poll()
r['capture_boundaries']['queued_old_session']={'old_session':old_sid,'new_session':m.session_id,'reopen_time_s':opened_at,'selection':safe(m.select_for_tick(c(),.05,.05)),'events':m.events}
m,s,c=rig();old_sid=m.session_id;s.q=[Frame(0,'read-started-in-old-session',100.,100.)]
def restart():m.close_all();c.advance(.01);m.open_all(choice)
s.read_hook=restart;pol=attempt(lambda:m.poll(max_frames_per_source=1));sel=attempt(lambda:m.select_for_tick(c(),.05,.05))
r['capture_boundaries']['inflight_old_read']={'old_session':old_sid,'new_session':m.session_id,'poll':pol,'selection':sel,'events':m.events}

# Read the exact frozen Round12 negative datasets without editing them.
D=W/'software_round012_dataset_cases'
for d in sorted(D.iterdir()):
    if d.is_dir():r['dataset'][d.name]=attempt(lambda d=d:check_dataset(d).as_dict())
for name in ['baseline','timestamp_nan','stats_null_std','episode_storage_offsets_wrong']:
    p=subprocess.run([sys.executable,str(S/'scripts/m3_dataset_check.py'),'--root',str(D/name),'--fps','20'],capture_output=True,text=True,encoding='utf-8',timeout=30)
    r['cli'][name]={'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}

from nexarm_transfer.capture import FakeFrameSource,ScheduledFrame
r['equal_boundary']={}
# No clock reversal: equality is legal for a non-decreasing/quantised clock.
m,src,c=rig();src.q=[Frame(0,'queued-before-close-at-same-time',100.,100.)];m.close_all();m.open_all(choice);m.poll()
r['equal_boundary']['no_flush_stamped']={'selection':safe(m.select_for_tick(c(),.05,.05)),'events':m.events}
for name,available,stamp in [('fake_flush_stamped_equal',100.,'auto'),('fake_flush_unstamped_equal',100.,None),('fake_flush_older_control',99.99,None)]:
    c=FakeClock();c.t=99.
    src=FakeFrameSource('author-strict-camera','camera',[MODE],[ScheduledFrame(available,0,available,'queued-in-old-session',host_stamp=stamp)],c)
    m=CaptureManager([src],{'solo':['camera']},clock=c,wall_clock=lambda:1000.);m.open_all(choice);c.t=100.;m.close_all();m.open_all(choice);pol=m.poll()
    r['equal_boundary'][name]={'selection':safe(m.select_for_tick(c(),.05,.05)),'calls':src.calls,'events':m.events,'poll':safe(pol)}
# Correct queue isolation is a causal drain, even if the clock stays equal.
class DrainingSource(Source):
    def flush(self):self.calls.append('flush');self.q.clear()
c=FakeClock();src=DrainingSource();m=CaptureManager([src],{'solo':['camera']},clock=c,wall_clock=lambda:1000.);m.open_all(choice)
src.q=[Frame(0,'old',None,None)];m.close_all();m.open_all(choice);m.poll();empty=m.select_for_tick(c(),.05,.05)
src.q=[Frame(0,'new-appended-after-flush',None,None)];m.poll();fresh=m.select_for_tick(c(),.05,.05)
r['equal_boundary']['actual_drain_control']={'after_drain':safe(empty),'new_frame':safe(fresh),'calls':src.calls}
# Unknown attribution stays diagnostic-only for an unstamped no-flush source.
m,src,c=rig();src.q=[Frame(0,'unknown',None,None)];m.poll();r['unverified_control']=safe(m.select_for_tick(c(),.05,.05))
assert 'exception' in r['capture_boundaries']['rollback']['selection']
assert not r['capture_boundaries']['queued_old_session']['selection']['complete']
assert not r['capture_boundaries']['inflight_old_read']['selection']['returned']['complete']
assert all(r['equal_boundary'][n]['selection']['complete'] for n in ['no_flush_stamped','fake_flush_stamped_equal','fake_flush_unstamped_equal'])
assert not r['equal_boundary']['fake_flush_older_control']['selection']['complete']
assert not empty['complete'] and fresh['complete'] and not r['unverified_control']['complete']
r=safe(r)
(W/'software_round018_independent_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'old_rollback':r['capture_boundaries']['rollback']['selection'],'old_queued_complete':r['capture_boundaries']['queued_old_session']['selection']['complete'],'old_inflight_complete':r['capture_boundaries']['inflight_old_read']['selection']['returned']['complete'],'equal_boundary_complete':{k:v['selection']['complete'] for k,v in r['equal_boundary'].items() if 'selection' in v},'equal_unstamped_selected':r['equal_boundary']['fake_flush_unstamped_equal']['selection']['sources']['camera'],'correct_drain_control':[empty['complete'],fresh['complete']],'unverified_complete':r['unverified_control']['complete'],'cli_exit':{k:v['exit_code'] for k,v in r['cli'].items()}},indent=2))
