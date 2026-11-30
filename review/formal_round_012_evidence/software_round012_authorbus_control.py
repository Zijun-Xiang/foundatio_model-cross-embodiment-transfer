"""Independent exact failure ordering in the submitted strict FakeFrameBus."""
import dataclasses,json,pathlib,sys
W=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(W/'software_round012_snapshot/src'))
from nexarm_transfer.command_guard import JointLimits
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.guarded_follower import GuardedFollower
from nexarm_transfer.fake_bus import FakeFrameBus,FakeClock,good_frame

def snap(f,b):
    return {'state':f.state,'torque':f.torque,'physical_torque_in_fake_device':b.torque,'resources':f.resources,
        'pending':dict(f.cleanup_pending),'open':b.is_open,'bridge':b.bridge,'epoch':f.epoch,
        'torque_touched':f._torque_touched,'seeded':f.guard.seeded,'calls':list(b.calls),'events':[dataclasses.asdict(e) for e in f.events]}

R={}
for reconnect in [False,True]:
    c=FakeClock();b=FakeFrameBus([good_frame((2000,)*6)],strict=True)
    f=GuardedFollower(b,JOINT_NAMES,[JointLimits(n) for n in JOINT_NAMES],clock=c)
    f.connect();f.read_state()
    if reconnect:
        assert f.arm(True).accepted and f.disconnect()
        f.connect();b.replies=[good_frame((2000,)*6)];c.advance(.01);f.read_state()
        assert f.torque=='known_off'
    before=snap(f,b);inner={}
    def stop_then_fail():
        inner['result']=f.disconnect();inner['state']=f.state
        raise OSError('failure after enable delivered and disconnect requested')
    b.hooks[('set_torque','after')]=stop_then_fail
    result=f.arm(True);n=len(b.calls);again=f.disconnect()
    R['reconnected_known_off' if reconnect else 'initial_unknown']={'before':before,'arm':dataclasses.asdict(result),'inner':inner,'again':again,'retry_calls':b.calls[n:],'final':snap(f,b)}
assert R['reconnected_known_off']['final']['physical_torque_in_fake_device'] is False
assert R['reconnected_known_off']['final']['state']=='disconnected'
assert R['reconnected_known_off']['retry_calls']==[] and R['reconnected_known_off']['again'] is True
assert R['initial_unknown']['final']['physical_torque_in_fake_device'] is False
# The new report must preserve that the positive-control cleanup really confirmed
# off; the outer enable exception subsequently overwrites its accounting to unknown.
assert any(e['kind']=='torque_off' for e in R['initial_unknown']['final']['events'])
assert R['initial_unknown']['final']['torque']=='known_off'
assert R['reconnected_known_off']['final']['torque']=='known_off'
R['scope']='No real device. Submitted strict fake bus and public wrapper calls only. Real I/O ordering remains unverified.'
(W/'software_round012_authorbus_results.json').write_text(json.dumps(R,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({k:{'final_state':v['final']['state'],'final_torque':v['final']['torque'],'fake_physical_torque':v['final']['physical_torque_in_fake_device'],'retry_calls':v['retry_calls']} for k,v in R.items() if isinstance(v,dict)},indent=2))
