"""Independent bus, raw protocol frames and public wrapper calls. No serial/camera/model."""
import copy,dataclasses,json,math,pathlib,struct,sys
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round006_snapshot';sys.path.insert(0,str(S/'src'))
from nexarm_transfer import protocol as P
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.command_guard import JointLimits,CommandGuard,parse_target
from nexarm_transfer.guarded_follower import GuardedFollower
def frame(v=2000):return P.build_frame(P.SYSTEM_ID,P.CMD_READ_POS,struct.pack('<6h',*([v]*6)))
class Clock:
    def __init__(self):self.t=100.
    def __call__(self):return self.t
class Bus:
    def __init__(self,c):self.clock=c;self.is_open=False;self.bridge=False;self.torque=None;self.pending=[];self.replies=[];self.calls=[];self.written=[];self.fail={};self.hooks={}
    def hit(self,name,when):
        self.calls.append([name,when])
        if self.fail.get(name)==when:
            self.fail.pop(name);raise OSError('review injected '+name+' '+when)
        hook=self.hooks.pop((name,when),None)
        if hook:hook()
    def open(self):self.hit('open','before');self.is_open=True;self.hit('open','after')
    def close(self):self.hit('close','before');self.is_open=False;self.hit('close','after')
    def enter_bridge(self):self.hit('enter_bridge','before');self.bridge=True;self.hit('enter_bridge','after')
    def exit_bridge(self):self.hit('exit_bridge','before');self.bridge=False;self.hit('exit_bridge','after')
    def flush(self):self.hit('flush','before');self.pending.clear();self.hit('flush','after')
    def request_positions(self):
        self.hit('request_positions','before');r=self.pending.pop(0) if self.pending else self.replies.pop(0) if self.replies else None
        if callable(r):r=r()
        self.hit('request_positions','after');return r
    def write_positions(self,v):self.hit('write_positions','before');self.written.append(list(v));self.hit('write_positions','after')
    def set_torque(self,on):self.hit('torque_on' if on else 'torque_off','before');self.torque=on;self.hit('torque_on' if on else 'torque_off','after')
def make(**kwargs):
    c=Clock();b=Bus(c);f=GuardedFollower(b,JOINT_NAMES,[JointLimits(n) for n in JOINT_NAMES],clock=c,validator_kwargs={'max_stale_s':1},guard_kwargs={'max_delta_per_tick':100,'max_observation_age_s':.5},**kwargs);return f,b,c
def attempt(fn):
    try:
        x=fn();return {'returned':dataclasses.asdict(x) if dataclasses.is_dataclass(x) else x}
    except Exception as e:return {'exception':type(e).__name__,'message':str(e)}
def snap(f,b):return {'state':f.state,'torque':f.torque,'device_torque':b.torque,'open':b.is_open,'bridge':b.bridge,'generation':f.generation,'session':f.session,'frames_seen':f.validator.frames_seen,'boundary_seq':f._boundary_seq,'seeded':f.guard.seeded,'last_sent':f.guard.last_sent,'latest_t':f.latest_sample.t if f.latest_sample else None,'latest_seq':f.latest_sample.seq if f.latest_sample else None,'writes_confirmed':f.writes,'written':copy.deepcopy(b.written),'rejection_count':f._consecutive_rejections,'fault_reason':f.fault_reason,'events':[dataclasses.asdict(e) for e in f.events]}
def armed():
    f,b,c=make();f.connect();b.replies=[frame()];f.read_state();assert f.arm(True).accepted;return f,b,c
R={}
R['write_failures']={}
for when in ['before','after']:
    f,b,c=armed();b.fail['write_positions']=when;err=attempt(lambda:f.command([3000]*6));bad=snap(f,b);retry=attempt(lambda:f.command([3000]*6));f.clear_stop(True);no_read=attempt(lambda:f.arm(True));b.replies=[frame()];c.t+=.01;f.read_state();arm=attempt(lambda:f.arm(True));r=attempt(lambda:f.command([3000]*6))
    R['write_failures'][when]={'failure':err,'after_failure':bad,'retry':retry,'arm_without_new_read':no_read,'fresh_arm':arm,'first_after_resync':r,'final':snap(f,b)}
R['enable_failures']={}
for when in ['before','after']:
    f,b,c=make();f.connect();b.replies=[frame()];f.read_state();b.fail['torque_on']=when;err=attempt(lambda:f.arm(True));bad=snap(f,b);f.disconnect();R['enable_failures'][when]={'result':err,'after_error':bad,'after_disconnect':snap(f,b)}
R['single_disconnect_failures']={}
for method in ['torque_off','exit_bridge','close']:
    for when in ['before','after']:
        f,b,c=armed();b.fail[method]=when;f.disconnect();bad=snap(f,b);r=attempt(lambda:f.command([2100]*6));R['single_disconnect_failures'][method+'_'+when]={'after_error':bad,'next_command':r}
f,b,c=armed();b.fail={'torque_off':'before','exit_bridge':'before','close':'before'};f.disconnect();bad=snap(f,b);before=len(b.calls);f.disconnect();R['combined_teardown_retry']={'after_first':bad,'second_disconnect_bus_calls':b.calls[before:],'after_second':snap(f,b)}
f,b,c=make();b.fail={'enter_bridge':'after','close':'before'};result=attempt(f.connect);bad=snap(f,b);before=len(b.calls);f.disconnect();R['partial_connect_cleanup_retry']={'connect':result,'after_error':bad,'disconnect_calls':b.calls[before:],'after_disconnect':snap(f,b)}
R['flush_residuals']={}
for mode in ['success','missing','raises']:
    f,b,c=make();f.connect();b.pending=[frame(1234)];b.replies=[frame(2000)]
    if mode=='missing':b.flush=None
    if mode=='raises':b.fail['flush']='before'
    s=f.read_state();r=attempt(lambda:f.arm(True));cmd=attempt(lambda:f.command([2000]*6));R['flush_residuals'][mode]={'sample':dataclasses.asdict(s),'arm':r,'command':cmd,'after':snap(f,b),'calls':b.calls}
f,b,c=armed();old=f.latest_sample
for _ in range(4):c.t+=.01;f.read_state()
R['unhealthy_latest_cannot_be_bypassed']={'old_sample_t':old.t,'latest_motion_ok':f.latest_sample.motion_ok,'command':attempt(lambda:f.command([2200]*6)),'final':snap(f,b)}
f,b,c=armed();f.stop('boundary');f.clear_stop(True);R['sequential_recovery_boundary']={'arm_without_read':attempt(lambda:f.arm(True)),'after':snap(f,b)}
f,b,c=armed();b.fail['request_positions']='before';err=attempt(f.read_state);R['read_io_error']={'read':err,'command':attempt(lambda:f.command([2200]*6)),'final':snap(f,b)}
f,b,c=armed();c.t+=.4;first=attempt(lambda:f.command([2050]*6));c.t=100.1;R['clock_rollback']={'first':first,'second':attempt(lambda:f.command([2100]*6)),'final':snap(f,b)}
f,b,c=make();f.connect()
def late():c.t+=2.;return frame()
b.replies=[late];s=f.read_state();R['late_reply']={'sample':dataclasses.asdict(s),'arm':attempt(lambda:f.arm(True)),'cache_values':f.validator._last_value,'after':snap(f,b)}
f,b,c=make(read_budget_s=float('inf'));f.connect()
def slow():c.t+=.3;return frame()
b.replies=[slow];s=f.read_state();R['infinite_read_budget']={'constructor_accepted':True,'sample_late':s.late,'elapsed':.3,'arm':attempt(lambda:f.arm(True)),'after':snap(f,b)}
# Model stop/reconnect occurring while a transport call has not returned. No
# threads needed: public lifecycle methods are invoked by a one-shot callback.
R['inflight_read_boundaries']={}
for action in ['stop_clear','disconnect_reconnect']:
    f,b,c=armed();initial=f.session;c.t+=.01;times={}
    def crossing():
        times['request_start']=c.t;c.t+=.01
        if action=='stop_clear':f.stop('stop during in-flight read');f.clear_stop(True)
        else:f.disconnect(disable_torque=False);f.connect()
        times['recovery']=c.t;c.t+=.01;return frame(1234)
    b.replies=[crossing];s=f.read_state();res=attempt(lambda:f.arm(True));cmd=attempt(lambda:f.command([2000]*6));R['inflight_read_boundaries'][action]={'initial_session':initial,'times':times,'sample':dataclasses.asdict(s),'arm':res,'command':cmd,'final':snap(f,b)}
f,b,c=make();f.connect();b.replies=[frame()];f.read_state();b.hooks[('torque_on','after')]=lambda:f.stop('stop while enable call returns');res=attempt(lambda:f.arm(True));R['enable_completion_overrides_stop']={'arm':res,'after':snap(f,b),'next_command':attempt(lambda:f.command([2050]*6))}
f,b,c=armed();b.hooks[('write_positions','after')]=lambda:f.stop('stop while write call returns');R['write_completion_after_stop']={'command':attempt(lambda:f.command([2050]*6)),'after':snap(f,b)}
f,b,c=armed();bad=[attempt(lambda:f.command([10**400]*6)) for _ in range(3)];R['overflow_target']={'attempts':bad,'after':snap(f,b)}
f,b,c=armed();rows=[attempt(lambda:f.command(x)) for x in ['abc',None,['x']*6]];R['ordinary_bad_targets']={'attempts':rows,'after':snap(f,b)}
R['scope']='All bus effects are fake. In-flight callback scenarios model lifecycle changes during an outstanding I/O call, as the supplied teardown re-entry test does; no claim of real OS/firmware timings.'
(W/'software_round006_fault_results.json').write_text(json.dumps(R,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'scenario_groups':len(R)-1,'flush_seed':{k:v['arm'] for k,v in R['flush_residuals'].items()},'inflight_arm':{k:v['arm'] for k,v in R['inflight_read_boundaries'].items()},'overflow':R['overflow_target']['attempts'],'teardown_retry_calls':R['combined_teardown_retry']['second_disconnect_bus_calls'],'enable_overrides_stop_state':R['enable_completion_overrides_stop']['after']['state']},indent=2),flush=True)
