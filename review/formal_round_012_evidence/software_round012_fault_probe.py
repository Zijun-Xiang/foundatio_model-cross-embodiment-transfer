"""Independent Round 12 public-API fault probe. Pure offline raw-frame bus; no devices.

The strict bus refuses new I/O after close and torque/position I/O outside bridge mode.
One-shot callbacks model boundaries while already-issued I/O has not returned. No OS
thread timing or physical device guarantees are inferred from these simulations.
"""
import copy
import dataclasses
import json
import pathlib
import struct
import sys

W = pathlib.Path(__file__).resolve().parent
S = W / 'software_round012_snapshot'
sys.path.insert(0, str(S / 'src'))
from nexarm_transfer import protocol as P
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.command_guard import JointLimits
from nexarm_transfer.guarded_follower import GuardedFollower


def frame(v=2000):
    return P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, struct.pack('<6h', *([v] * 6)))


class Clock:
    def __init__(self): self.t = 100.0
    def __call__(self): return self.t


class Bus:
    def __init__(self, clock):
        self.clock = clock
        self.is_open = self.bridge = False
        self.torque = None
        self.pending, self.replies, self.calls, self.written = [], [], [], []
        self.fail, self.hooks = {}, {}

    def hit(self, name, when):
        self.calls.append([name, when])
        if self.fail.get(name) == when:
            self.fail.pop(name)
            raise OSError('review injected ' + name + ' ' + when)
        hook = self.hooks.pop((name, when), None)
        if hook: hook()

    def require(self, name, bridge=False):
        if not self.is_open or (bridge and not self.bridge):
            self.calls.append([name, 'refused_closed_or_no_bridge', self.is_open, self.bridge])
            raise OSError('transport closed or bridge off: ' + name)

    def open(self):
        self.hit('open', 'before'); self.is_open = True; self.hit('open', 'after')

    def close(self):
        self.hit('close', 'before'); self.is_open = False; self.hit('close', 'after')

    def enter_bridge(self):
        self.require('enter_bridge'); self.hit('enter_bridge', 'before')
        self.bridge = True; self.hit('enter_bridge', 'after')

    def exit_bridge(self):
        self.require('exit_bridge'); self.hit('exit_bridge', 'before')
        self.bridge = False; self.hit('exit_bridge', 'after')

    def flush(self):
        self.require('flush'); self.hit('flush', 'before')
        self.pending.clear(); self.hit('flush', 'after')

    def request_positions(self):
        self.require('request_positions', True); self.hit('request_positions', 'before')
        raw = self.pending.pop(0) if self.pending else self.replies.pop(0) if self.replies else None
        if callable(raw): raw = raw()
        self.hit('request_positions', 'after')
        return raw

    def write_positions(self, positions):
        self.require('write_positions', True); self.hit('write_positions', 'before')
        self.written.append(list(positions)); self.hit('write_positions', 'after')

    def set_torque(self, on):
        name = 'torque_on' if on else 'torque_off'
        self.require(name, True); self.hit(name, 'before')
        self.torque = on; self.hit(name, 'after')


def make(**kw):
    c = Clock(); b = Bus(c)
    f = GuardedFollower(b, JOINT_NAMES, [JointLimits(n) for n in JOINT_NAMES], clock=c,
        validator_kwargs={'max_stale_s': 1}, guard_kwargs={'max_delta_per_tick': 100, 'max_observation_age_s': .5}, **kw)
    return f, b, c


def fresh(f, b, c):
    c.t += .01; b.replies = [frame()]; return f.read_state()


def armed():
    f, b, c = make(); f.connect(); fresh(f, b, c)
    assert f.arm(True).accepted
    return f, b, c


def attempt(fn):
    try:
        x = fn()
        return {'returned': dataclasses.asdict(x) if dataclasses.is_dataclass(x) else x}
    except Exception as e:
        return {'exception': type(e).__name__, 'message': str(e)}


def snapshot(f, b):
    return {'state': f.state, 'epoch': f.epoch, 'generation': f.generation, 'session': f.session,
        'resources': f.resources, 'cleanup_pending': copy.deepcopy(f.cleanup_pending), 'cleanup_attempts': f.cleanup_attempts,
        'torque': f.torque, 'device_torque': b.torque, 'open': b.is_open, 'bridge': b.bridge,
        'frames_seen': f.validator.frames_seen, 'boundary_seq': f._boundary_seq,
        'seeded': f.guard.seeded, 'last_sent': f.guard.last_sent,
        'latest_t': f.latest_sample.t if f.latest_sample else None,
        'latest_seq': f.latest_sample.seq if f.latest_sample else None,
        'latest_values': f.latest_sample.values() if f.latest_sample else None,
        'writes_confirmed': f.writes, 'writes_unconfirmed': f.writes_unconfirmed,
        'written': copy.deepcopy(b.written), 'rejection_count': f._consecutive_rejections,
        'fault_reason': f.fault_reason, 'io_depth': f._io_depth,
        'events': [dataclasses.asdict(e) for e in f.events], 'calls': copy.deepcopy(b.calls)}


R = {'scope': __doc__, 'module': sys.modules[GuardedFollower.__module__].__file__}

# Reproduce the exact old defect families and controls under the new implementation.
R['old_read_boundaries'] = {}
for boundary in ['stop_clear', 'disconnect_reconnect']:
    f, b, c = armed()
    def crossing():
        c.t += .01
        if boundary == 'stop_clear': f.stop('review'); f.clear_stop(True)
        else: f.disconnect(False); f.connect()
        c.t += .01
        return frame(1234)
    b.replies = [crossing]
    R['old_read_boundaries'][boundary] = {'read': attempt(f.read_state), 'arm_without_new_read': attempt(lambda: f.arm(True)), 'after': snapshot(f, b)}

for name, op in [('enable_after_stop', 'torque_on'), ('write_after_stop', 'write_positions')]:
    f, b, c = armed()
    if op == 'torque_on': f.stop('prepare'); f.clear_stop(True); fresh(f, b, c)
    b.hooks[(op, 'after')] = lambda: f.stop('during IO')
    result = attempt(lambda: f.arm(True) if op == 'torque_on' else f.command([2050]*6))
    R[name] = {'result': result, 'after': snapshot(f, b)}

R['constructor_budget'] = {}
for value in [float('inf'), float('nan'), 0, -1, True, '0.1']:
    R['constructor_budget'][repr(value)] = attempt(lambda: make(read_budget_s=value))
c = Clock(); b = Bus(c); b.flush = None
R['missing_flush_constructor'] = attempt(lambda: GuardedFollower(b, JOINT_NAMES, [JointLimits(n) for n in JOINT_NAMES], clock=c))
R['unbacked_isolation'] = attempt(lambda: GuardedFollower(b, JOINT_NAMES, [JointLimits(n) for n in JOINT_NAMES], clock=c, transport_contract='isolated_request_response'))
b.attribution_guarantee = 'isolated_request_response'
f = GuardedFollower(b, JOINT_NAMES, [JointLimits(n) for n in JOINT_NAMES], clock=c, transport_contract='isolated_request_response')
f.connect(); b.replies = [frame()]; f.read_state()
R['declared_isolation'] = {'after': snapshot(f, b)}

R['flush_residuals'] = {}
for mode in ['success', 'missing_runtime', 'raises']:
    f, b, c = make(); f.connect(); b.pending = [frame(1234)]; b.replies = [frame()]
    if mode == 'missing_runtime': b.flush = None
    if mode == 'raises': b.fail['flush'] = 'before'
    r = attempt(f.read_state)
    R['flush_residuals'][mode] = {'read': r, 'arm': attempt(lambda: f.arm(True)), 'after': snapshot(f, b)}

R['after_read_flush_failure'] = {}
for mode in ['timeout', 'late']:
    f, b, c = make(); f.connect()
    def reply():
        if mode == 'late': c.t += 2
        b.fail['flush'] = 'before'
        return None if mode == 'timeout' else frame()
    b.replies = [reply]
    R['after_read_flush_failure'][mode] = {'read': attempt(f.read_state), 'after': snapshot(f, b)}

R['reentry'] = {}
for io in ['flush', 'request_positions']:
    f, b, c = armed(); seen = {}
    def reenter():
        seen['read'] = attempt(f.read_state); seen['arm'] = attempt(lambda: f.arm(True))
        seen['command'] = attempt(lambda: f.command([2050]*6))
    b.hooks[(io, 'after')] = reenter; fresh(f, b, c)
    R['reentry'][io] = {'inner': seen, 'after': snapshot(f, b)}

def raising_iterable():
    yield 2000
    raise RuntimeError('test iterator failure')
R['bad_targets'] = {}
for mode in ['huge_int', 'raising_iterable']:
    f, b, c = armed()
    results = [attempt(lambda: f.command([10**400]*6 if mode == 'huge_int' else raising_iterable())) for _ in range(3)]
    R['bad_targets'][mode] = {'results': results, 'after': snapshot(f, b)}

f, b, c = armed(); b.fail = {'torque_off': 'before', 'exit_bridge': 'before', 'close': 'before'}
first = f.disconnect(); before = snapshot(f, b); second = f.disconnect()
R['all_cleanup_failed_then_retry_control'] = {'first': first, 'before': before, 'second': second, 'after': snapshot(f, b)}

# Dependency-aware cleanup: pending commands need the transport that cleanup closed.
R['cleanup_retry_after_close'] = {}
for method in ['torque_off', 'exit_bridge']:
    for when in ['before', 'after']:
        f, b, c = armed(); b.fail[method] = when
        tries = []
        for _ in range(3): tries.append({'disconnect': attempt(f.disconnect), 'after': snapshot(f, b)})
        R['cleanup_retry_after_close'][method + '_' + when] = tries

# Error in an OLD operation must not overwrite a cleanup_pending lifecycle state.
f, b, c = armed()
inside = {}
def incomplete_disconnect():
    b.fail = {'torque_off': 'before', 'exit_bridge': 'before', 'close': 'before'}
    inside['disconnect'] = f.disconnect()
    inside['after_disconnect'] = snapshot(f, b)
    b.fail['flush'] = 'before'
b.hooks[('request_positions', 'after')] = incomplete_disconnect
b.replies = [frame(1234)]
read = attempt(f.read_state); after_read = snapshot(f, b)
f.clear_stop(True); reread = attempt(lambda: fresh(f, b, c)); arm = attempt(lambda: f.arm(True)); cmd = attempt(lambda: f.command([2050]*6))
R['pending_cleanup_clobbered_by_discard_flush_fault'] = {'inside': inside, 'read': read, 'after_read': after_read,
    'fresh_read': reread, 'arm': arm, 'command': cmd, 'final': snapshot(f, b)}

# Successful disconnect must not be undone by a later flush of a closed port.
f, b, c = armed(); b.hooks[('request_positions', 'after')] = lambda: f.disconnect()
b.replies = [frame(1234)]
read = attempt(f.read_state); before_clear = snapshot(f, b); f.clear_stop(True)
R['discard_flush_after_successful_disconnect'] = {'read': read, 'before_clear': before_clear, 'after_clear': snapshot(f, b), 'fresh_read': attempt(lambda: fresh(f, b, c)), 'final': snapshot(f, b)}

# A completion failure can likewise supersede cleanup_pending (read, enable, write).
R['old_io_failure_overrides_cleanup'] = {}
for name, method in [('read', 'request_positions'), ('enable', 'torque_on'), ('write', 'write_positions')]:
    f, b, c = armed()
    if name == 'enable': f.stop('prepare'); f.clear_stop(True); fresh(f, b, c)
    def teardown():
        b.fail.update({'torque_off': 'before', 'exit_bridge': 'before', 'close': 'before'})
        f.disconnect()
        # The original call now fails after the teardown boundary.
        raise OSError('outstanding IO failed after teardown')
    b.hooks[(method, 'after')] = teardown; b.replies = [frame()]
    op = f.read_state if name == 'read' else lambda: f.arm(True) if name == 'enable' else f.command([2050]*6)
    result = attempt(op); after = snapshot(f, b); f.clear_stop(True)
    fresh_result = attempt(lambda: fresh(f, b, c)); arm = attempt(lambda: f.arm(True)); cmd = attempt(lambda: f.command([2050]*6))
    R['old_io_failure_overrides_cleanup'][name] = {'result': result, 'after_error': after, 'fresh_read': fresh_result,
        'arm': arm, 'command': cmd, 'final': snapshot(f, b)}

# Disconnect can finish while an already-started torque-enable has not completed.
# The fake permits an operation accepted while open to apply later; no new I/O is
# accepted on a closed port. This models outstanding bytes, not a real bus claim.
f, b, c = make(); f.connect(); fresh(f, b, c)
inner = {}
def teardown_before_enable_effect():
    inner['disconnect'] = f.disconnect(); inner['after'] = snapshot(f, b)
b.hooks[('torque_on', 'before')] = teardown_before_enable_effect
arm = attempt(lambda: f.arm(True)); after_arm = snapshot(f, b); n = len(b.calls); retry = attempt(f.disconnect)
R['outstanding_enable_after_disconnect'] = {'inner': inner, 'arm': arm, 'after_arm': after_arm, 'disconnect_again': retry,
    'retry_calls': b.calls[n:], 'final': snapshot(f, b)}

# Connect itself remains outstanding; cancel should not report success then open.
f, b, c = make(); inner = {}
def cancel_connect():
    inner['disconnect'] = f.disconnect(); inner['after'] = snapshot(f, b)
b.hooks[('open', 'after')] = cancel_connect
R['disconnect_during_connect'] = {'connect': attempt(f.connect), 'inner': inner, 'final': snapshot(f, b)}

# A boundary in pre-request flush must not issue a new request on a closed port.
f, b, c = armed(); b.hooks[('flush', 'after')] = lambda: f.disconnect()
R['disconnect_during_pre_request_flush'] = {'read': attempt(f.read_state), 'final': snapshot(f, b)}


# Round 12 additions: failure after an enable effect with a stale known_off
# accounting state from a completed previous session.
R['enable_failure_with_deferred_cleanup'] = {}
for previous in ['fresh_unknown', 'reconnected_known_off']:
    for when in ['before', 'after']:
        if previous == 'fresh_unknown':
            f, b, c = make(); f.connect(); fresh(f,b,c)
        else:
            f,b,c = armed(); assert f.disconnect(); assert f.torque == 'known_off'
            f.connect(); fresh(f,b,c)
        before=snapshot(f,b); inner={}
        def cancel_and_fail():
            inner['return']=f.disconnect(); inner['state']=f.state
            raise OSError('enable failed after boundary: '+when)
        b.hooks[('torque_on',when)] = cancel_and_fail
        result=attempt(lambda:f.arm(True)); after=snapshot(f,b); n=len(b.calls); again=attempt(f.disconnect)
        R['enable_failure_with_deferred_cleanup'][previous+'_'+when]={'before':before,'inner':inner,'arm':result,'after':after,'again':again,'retry_calls':b.calls[n:],'final':snapshot(f,b)}

# Normal after-effect enable failure followed by a SEPARATE disconnect: control.
f,b,c=armed();f.disconnect();f.connect();fresh(f,b,c);b.fail['torque_on']='after'
res=attempt(lambda:f.arm(True));before=snapshot(f,b);off=attempt(f.disconnect)
R['enable_failure_sequential_disconnect_control']={'arm':res,'before_disconnect':before,'disconnect':off,'final':snapshot(f,b)}

# Dependency cleanup positive/negative controls in the strict independent bus.
f,b,c=armed();b.fail={'torque_off':'before','exit_bridge':'before','close':'before'}
tries=[{'result':attempt(f.disconnect),'after':snapshot(f,b)} for _ in range(4)]
R['all_three_step_failures_four_retries']=tries
f,b,c=armed();b.fail['exit_bridge']='after';first=attempt(lambda:f.disconnect(False));before=snapshot(f,b)
second=attempt(f.disconnect)
R['controlled_bridge_reentry']={'first':first,'before':before,'second':second,'final':snapshot(f,b)}
R['force_close_matrix']={}
for stage in ['torque_off','exit_bridge']:
    for close_failure in [None,'before','after']:
        f,b,c=armed();b.fail[stage]='before';f.disconnect();b.fail[stage]='before'
        if close_failure:b.fail['close']=close_failure
        result=attempt(lambda:f.disconnect(force_close=True)); after=snapshot(f,b)
        if f.state!='manual_recovery':
            b.fail[stage]='before'; retry=attempt(lambda:f.disconnect(force_close=True))
        else:retry=None
        closed=snapshot(f,b); blocked={'clear':attempt(lambda:f.clear_stop(True)),'arm':attempt(lambda:f.arm(True)),
            'command':attempt(lambda:f.command([2050]*6)),'connect':attempt(f.connect),'ack_false':attempt(lambda:f.acknowledge_manual_recovery(False))}
        ack=attempt(lambda:f.acknowledge_manual_recovery(True));final=snapshot(f,b)
        R['force_close_matrix'][stage+'_'+str(close_failure)]={'force_close':result,'after':after,'retry':retry,'before_ack':closed,'blocked':blocked,'ack_true':ack,'final':final}

R['connect_cancellation_matrix']={}
for method in ['open','enter_bridge','flush']:
    for when in ['before','after']:
        f,b,c=make();inner={}
        def cancel():inner['return']=f.disconnect();inner['state']=f.state
        b.hooks[(method,when)]=cancel
        res=attempt(f.connect);after=snapshot(f,b);retry=attempt(f.connect)
        R['connect_cancellation_matrix'][method+'_'+when]={'result':res,'inner':inner,'after':after,'retry':retry,'final':snapshot(f,b)}

R['post_read_flush_boundaries']={}
for kind in ['timeout','late']:
    f,b,c=armed();inner={}
    def respond():
        if kind=='late':c.t+=2
        def cancel():inner['return']=f.disconnect();inner['state']=f.state
        b.hooks[('flush','after')]=cancel
        return None if kind=='timeout' else frame()
    b.replies=[respond];res=attempt(f.read_state)
    R['post_read_flush_boundaries'][kind]={'read':res,'inner':inner,'final':snapshot(f,b)}

R['summary'] = {
    'enable_after_reconnect_failure_final': {k:{'state':v['final']['state'],'torque':v['final']['torque'],'device_torque':v['final']['device_torque'],'retry_calls':v['retry_calls']} for k,v in R['enable_failure_with_deferred_cleanup'].items()},
    'old_reads_discarded': all(v['read']['returned'] is None for v in R['old_read_boundaries'].values()),
    'old_enable_after_stop_state': R['enable_after_stop']['after']['state'],
    'old_write_after_stop_state': R['write_after_stop']['after']['state'],
    'old_bad_targets_stopped': all(v['after']['state'] == 'stopped' for v in R['bad_targets'].values()),
    'all_failed_cleanup_control_recovers': R['all_cleanup_failed_then_retry_control']['second'],
    'closed_transport_retry_final_states': {k: v[-1]['after']['state'] for k, v in R['cleanup_retry_after_close'].items()},
    'cleanup_bypass_state': R['pending_cleanup_clobbered_by_discard_flush_fault']['final']['state'],
    'cleanup_bypass_pending': R['pending_cleanup_clobbered_by_discard_flush_fault']['final']['cleanup_pending'],
    'cleanup_bypass_written': R['pending_cleanup_clobbered_by_discard_flush_fault']['final']['written'],
    'old_io_failure_bypass_states': {k: v['final']['state'] for k, v in R['old_io_failure_overrides_cleanup'].items()},
    'outstanding_enable_state': R['outstanding_enable_after_disconnect']['final']['state'],
    'outstanding_enable_physical': R['outstanding_enable_after_disconnect']['final']['device_torque'],
    'connect_cancel_final_state': R['disconnect_during_connect']['final']['state'],
}
(W / 'software_round012_fault_results.json').write_text(json.dumps(R, indent=2, allow_nan=False), encoding='utf-8')
print(json.dumps(R['summary'], indent=2), flush=True)
