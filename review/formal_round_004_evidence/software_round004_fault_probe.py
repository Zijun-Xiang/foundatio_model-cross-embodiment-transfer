"""Independent raw-frame fault injection. No hardware or model imports."""
import dataclasses,importlib.util,json,pathlib,struct,sys,copy,subprocess,hashlib
W=pathlib.Path(__file__).resolve().parent
S=W/'software_round004_snapshot'
sys.path.insert(0,str(S/'src'))
from nexarm_transfer import protocol as P
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.command_guard import JointLimits,CommandGuard
from nexarm_transfer.guarded_follower import GuardedFollower
from nexarm_transfer.state_validity import StateValidator
from nexarm_transfer.offline_acceptance import AcceptanceCriteria,evaluate_primary

def frame(v=2000):return P.build_frame(P.SYSTEM_ID,P.CMD_READ_POS,struct.pack('<6h',*([v]*6)))
class Clock:
    t=100.0
    def __call__(self):return self.t
class Bus:
    def __init__(self,clock):
        self.clock=clock;self.is_open=False;self.torque=False;self.replies=[frame()];self.calls=[];self.fail=None;self.success_writes=[];self.delay=0.
    def hit(self,name):
        self.calls.append(name)
        if self.fail==name:raise OSError('injected '+name)
    def open(self):self.hit('open');self.is_open=True
    def enter_bridge(self):self.hit('enter_bridge')
    def exit_bridge(self):self.hit('exit_bridge')
    def close(self):self.hit('close');self.is_open=False
    def set_torque(self,on):
        self.torque=on # model an error AFTER a hardware-side effect
        self.hit('torque_on' if on else 'torque_off')
    def request_positions(self):
        self.hit('request_positions');self.clock.t+=self.delay
        return self.replies.pop(0) if self.replies else None
    def write_positions(self,v):
        self.hit('write_positions');self.success_writes.append(list(v))
def make():
    c=Clock();b=Bus(c)
    f=GuardedFollower(b,JOINT_NAMES,[JointLimits(n) for n in JOINT_NAMES],clock=c,validator_kwargs={'max_stale_s':1},guard_kwargs={'max_delta_per_tick':100,'max_observation_age_s':.5})
    return f,b,c
def snap(f,b):return {'state':f.state,'torque_flag':f.torque_on,'fake_bus_torque':b.torque,'bus_open':b.is_open,'generation':f.generation,'seeded':f.guard.seeded,'last_sent':f.guard.last_sent,'last_sample_t':f.last_sample.t if f.last_sample else None,'writes':f.writes,'success_writes':copy.deepcopy(b.success_writes),'events':[dataclasses.asdict(e) for e in f.events]}
def attempt(fn):
    try:
        out=fn()
        return {'returned':dataclasses.asdict(out) if dataclasses.is_dataclass(out) else out}
    except Exception as e:return {'exception':type(e).__name__,'message':str(e)}
def armed():
    f,b,c=make();f.connect();s=f.read_state(now=100.);f.arm(s,100.,True)
    return f,b,c,s
R={}
f,b,c,s=armed();before=snap(f,b);b.fail='write_positions'
r=attempt(lambda:f.command([3000]*6,s,100.1));failed=snap(f,b);b.fail=None
retry=attempt(lambda:f.command([3000]*6,s,100.2))
R['write_failure_advances_reference']={'before':before,'error':r,'after_error':failed,'retry':retry,'after_retry':snap(f,b)}
f,b,c=make();f.connect();s=f.read_state(now=100.);b.fail='torque_on'
r=attempt(lambda:f.arm(s,100.,True));failed=snap(f,b);b.fail=None;cleanup=attempt(lambda:f.disconnect())
R['enable_failure_after_side_effect']={'error':r,'after_error':failed,'disconnect':cleanup,'after_disconnect':snap(f,b),'bus_calls':b.calls}
R['disconnect_failure_cleanup']={}
for fail in ['torque_off','exit_bridge','close']:
    f,b,c,s=armed();before=snap(f,b);b.fail=fail
    err=attempt(lambda:f.disconnect());after=snap(f,b);b.fail=None
    next_command=attempt(lambda:f.command([2400]*6,s,100.1))
    R['disconnect_failure_cleanup'][fail]={'before':before,'error':err,'after_error':after,'next_command':next_command,'final':snap(f,b),'bus_calls':b.calls,'fake_bus_write_does_not_check_open':'Used to expose wrapper state. A real closed bus may fail again; wrapper must reject before calling it.'}
f,b,c=make();b.fail='enter_bridge';err=attempt(lambda:f.connect());r=snap(f,b);b.fail=None;cleanup=attempt(lambda:f.disconnect())
R['partial_connect']={'error':err,'after_error':r,'disconnect':cleanup,'after_disconnect':snap(f,b),'bus_calls':b.calls}
f,b,c,s=armed();b.fail='request_positions';err=attempt(lambda:f.read_state(now=100.1));after=snap(f,b);b.fail=None
nextcmd=attempt(lambda:f.command([2400]*6,s,100.2))
R['read_exception_then_old_sample_command']={'read_error':err,'after_error':after,'next_command':nextcmd,'final':snap(f,b)}
f,b,c,s=armed();latest=[]
for t in [100.01,100.02,100.03,100.04]:
    c.t=t;latest.append(f.read_state(now=t))
before=snap(f,b);cmd=attempt(lambda:f.command([2400]*6,s,100.05))
R['same_session_old_sample_bypasses_latest_rejection']={'latest_motion_ok':latest[-1].motion_ok,'latest_reasons':[j.reason for j in latest[-1].joints],'old_sample_generation':s.generation,'current_generation':f.generation,'before_command':before,'command':cmd,'after_command':snap(f,b)}
f,b,c,s=armed();f.stop('review injected stop');f.clear_stop(True);rearm=attempt(lambda:f.arm(s,100.1,True))
R['clear_stop_reuses_pre_stop_sample']={'arm':rearm,'after':snap(f,b),'read_calls':b.calls.count('request_positions')}
f,b,c,s=armed();first=attempt(lambda:f.command([2400]*6,s,100.4));second=attempt(lambda:f.command([2400]*6,s,100.1))
R['consumer_time_rolls_back_between_commands']={'first':first,'second':second,'after':snap(f,b)}
left,lb,lc=make();right,rb,rc=make();left.connect();right.connect();ls=left.read_state(now=100.)
R['sample_from_other_follower']={'left_generation':left.generation,'right_generation':right.generation,'right_reads_before_arm':rb.calls.count('request_positions'),'arm':attempt(lambda:right.arm(ls,100.1,True)),'after':snap(right,rb)}
f,b,c,s=armed();f.disconnect(disable_torque=False);before=snap(f,b);f.connect()
R['reconnect_loses_known_torque_state']={'before_reconnect':before,'after_reconnect':snap(f,b),'bus_calls':b.calls}
f,b,c=make();f.connect();b.delay=2.;sample=f.read_state()
R['delayed_reply_no_deadline']={'request_started_at':100.,'return_clock':c.t,'sample_t':sample.t,'sample_motion_ok':sample.motion_ok,'arm':attempt(lambda:f.arm(sample,c.t,True)),'after':snap(f,b),'scope':'The fake returned a prequeued frame after 2 s. Current bytes-only transport has no acquisition/request identity; this establishes missing latency/provenance gating, not the measurement time of any real reply.'}
f,b,c,s=armed();bad=[attempt(lambda:f.command(['bad']*6,s,t)) for t in [100.1,100.2,100.3]];R['malformed_target_raises_before_guard']={'results':bad,'consecutive_rejections':f._consecutive_rejections,'after':snap(f,b)}

# Independent narrow regression checks for previously reported FR2-01/02/03.
cap=W/'software_round004_diagnostic_capture.bin';payload=struct.pack('<6h',*([2048]*5+[2000]));body=bytes([P.SYSTEM_ID,14,P.CMD_READ_POS])+payload;short=P.HEADER+body+bytes([P.full_checksum(body[:3])]);cap.write_bytes(short)
policy=P.LegacyChecksumPolicy('review-firmware-candidate','leader',str(cap),hashlib.sha256(short).hexdigest(),True)
diag=P.DiagnosticSession(policy,'leader')
coincident=bytearray(short);coincident[5]^=1
reg={}
for label,raw in [('short',short),('full',frame()),('coincident',bytes(coincident))]:
    d,e=diag.parse_position_reply(raw);v=StateValidator(JOINT_NAMES);sample=v.update_from_decoded(d,100.);g=CommandGuard([JointLimits(n) for n in JOINT_NAMES]);seed=g.seed_from_sample(sample,100.);guard=g.guard_sample([2100]*6,sample,100.)
    strict,se=P.parse_position_reply(raw)
    reg[label]={'diagnostic_error':str(e),'integrity':d.integrity,'trusted':d.trusted,'training_ok':sample.training_ok,'motion_ok':sample.motion_ok,'seed':dataclasses.asdict(seed),'guard':dataclasses.asdict(guard),'strict_accepts':strict is not None,'strict_error':str(se)}
reg['role_mismatch']=attempt(lambda:P.DiagnosticSession(policy,'follower'))
v=StateValidator(['a','b']);v.update([2000,2000],100.);s2=v.update([0,2000],100.1)
reg['mixed_clock_original_repro']={'sample_t':s2.t,'joint_measurement_times':[j.last_valid_time for j in s2.joints],'age_result':s2.age_or_reason(100.05)}
R['prior_issue_regression']=reg
run=S/'outputs/m0/smolvla_runs/20261128T232502_f5f7fa3a'
p=json.loads((run/'primary_report.json').read_text(encoding='utf-8'));replay=json.loads((run/'replay_report.json').read_text(encoding='utf-8'));criteria=AcceptanceCriteria(expected_revision=p['revision'])
faults={}
for label,mutation in [('null_missing_keys',lambda pp:pp['weights'].update(missing_keys=None)),('negative_repeat_error',lambda pp:pp['inference'].update(repeat_same_noise_max_abs_diff=-1.))]:
    pp=copy.deepcopy(p);mutation(pp);faults[label]=evaluate_primary(pp,replay,criteria).as_dict()
rr=copy.deepcopy(replay)
statkeys=[k for k in rr['artifact_sha256'] if k.endswith('.safetensors') and not k.endswith('/model.safetensors')]
for k in statkeys:rr['artifact_sha256'][k]='0'*64
faults['all_four_stats_hashes_changed']=evaluate_primary(p,rr,criteria).as_dict()
rr2=copy.deepcopy(replay)
for k in statkeys:rr2['artifact_sha256'].pop(k)
faults['all_four_stats_hashes_missing']=evaluate_primary(p,rr2,criteria).as_dict()
R['acceptance_faults']=faults
(W/'software_round004_fault_results.json').write_text(json.dumps(R,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'scenario_count':len(R),'write_failure_state':R['write_failure_advances_reference']['after_error']['state'],'write_failure_reference':R['write_failure_advances_reference']['after_error']['last_sent'],'retry_sent':R['write_failure_advances_reference']['retry']['returned']['sent'],'old_sample_after_unusable_accepted':R['same_session_old_sample_bypasses_latest_rejection']['command']['returned']['sent'] is not None,'statistics_mismatch_accepted':faults['all_four_stats_hashes_changed']['passed'],'statistics_missing_accepted':faults['all_four_stats_hashes_missing']['passed']},indent=2))
