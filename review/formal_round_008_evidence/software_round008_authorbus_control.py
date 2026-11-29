"""Finite offline confirmation using the submitted FakeFrameBus, not reviewer's bus."""
import dataclasses
import json
import pathlib
import sys
W = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(W / 'software_round008_snapshot/src'))
from nexarm_transfer.command_guard import JointLimits
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.guarded_follower import GuardedFollower
from nexarm_transfer.fake_bus import FakeFrameBus, FakeClock, good_frame

def make():
    c = FakeClock(); b = FakeFrameBus([good_frame((2000,)*6)])
    f = GuardedFollower(b, JOINT_NAMES, [JointLimits(n) for n in JOINT_NAMES], clock=c)
    return f,b,c

def snap(f,b):
    return {'state': f.state, 'resources': f.resources, 'torque': f.torque, 'device_torque': b.torque,
        'cleanup_pending': dict(f.cleanup_pending), 'cleanup_attempts': f.cleanup_attempts,
        'is_open': b.is_open, 'bridge': b.bridge, 'epoch': f.epoch, 'seeded': f.guard.seeded,
        'calls': list(b.calls), 'events': [dataclasses.asdict(e) for e in f.events]}

R = {}
f,b,c = make(); f.connect(); f.read_state(); inner = {}
def disconnect_in_enable():
    inner['result'] = f.disconnect(); inner['after'] = snap(f,b)
b.hooks[('set_torque','before')] = disconnect_in_enable
result = f.arm(True); n = len(b.calls); again = f.disconnect()
R['enable_before_disconnect'] = {'arm':dataclasses.asdict(result),'inner':inner,'retry':again,'retry_calls':b.calls[n:],'final':snap(f,b)}
assert not result.accepted and again and b.torque and f.state == 'disconnected' and f.torque == 'unknown' and not b.calls[n:]

f,b,c = make(); inner = {}
def cancel():
    inner['result'] = f.disconnect(); inner['after'] = snap(f,b)
b.hooks[('open','after')] = cancel
f.connect()
R['disconnect_during_connect'] = {'inner':inner,'final':snap(f,b)}
assert inner['result'] and inner['after']['is_open'] and f.state == 'connected' and b.is_open and b.bridge

R['scope'] = 'All effects are in the submitted FakeFrameBus; this proves wrapper state transitions under its documented before/after hook schedules, not hardware execution ordering.'
(W/'software_round008_authorbus_results.json').write_text(json.dumps(R,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'assertions':'passed','enable_final':R['enable_before_disconnect']['final']['state'],
    'enable_torque':R['enable_before_disconnect']['final']['torque'],'simulated_torque':R['enable_before_disconnect']['final']['device_torque'],
    'connect_cancel_final':R['disconnect_during_connect']['final']['state']},indent=2))
