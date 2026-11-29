"""M2 control chain with a FakeFrameBus: parser -> validator -> guard -> bus, connect/reconnect lifecycle. No serial port."""
import struct

import pytest

from nexarm_transfer import protocol as P
from nexarm_transfer.command_guard import JointLimits
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.guarded_follower import GuardedFollower


def payload(vals):
    return b"".join(struct.pack("<h", v) for v in vals)


def good_frame(vals=(2048, 2048, 2048, 2048, 2048, 2000)):
    return P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, payload(list(vals)))


def short_frame(vals=(2048, 2048, 2048, 2048, 2048, 2000)):
    body = bytes([P.SYSTEM_ID, 14, P.CMD_READ_POS]) + payload(list(vals))
    return P.HEADER + body + bytes([P.full_checksum(body[:3])])


class FakeFrameBus:
    """Scripted raw replies; records every call. Never touches a port."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self._open = False

    @property
    def is_open(self):
        return self._open

    def open(self):
        self._open = True
        self.calls.append(("open",))

    def close(self):
        self._open = False
        self.calls.append(("close",))

    def enter_bridge(self):
        self.calls.append(("enter_bridge",))

    def exit_bridge(self):
        self.calls.append(("exit_bridge",))

    def request_positions(self):
        self.calls.append(("request_positions",))
        if not self.replies:
            return None
        return self.replies.pop(0)

    def write_positions(self, positions):
        self.calls.append(("write_positions", list(positions)))

    def set_torque(self, on):
        self.calls.append(("set_torque", bool(on)))


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(replies, **kw):
    clk = Clock()
    bus = FakeFrameBus(replies)
    f = GuardedFollower(bus, JOINT_NAMES, [JointLimits(n) for n in JOINT_NAMES], clock=clk, validator_kwargs={"max_stale_s": 1.0}, guard_kwargs={"max_delta_per_tick": 100, "max_observation_age_s": 0.5}, **kw)
    return f, bus, clk


def test_connect_does_not_enable_torque_and_starts_a_new_generation():
    f, bus, _ = make([])
    gen = f.connect()
    assert f.state == "connected" and f.torque_on is False
    assert ("set_torque", True) not in bus.calls
    assert bus.calls[:2] == [("open",), ("enter_bridge",)]
    assert gen == f.generation and not f.guard.seeded


def test_read_state_goes_through_strict_parser():
    f, bus, clk = make([good_frame(), P.build_frame(P.SYSTEM_ID, P.CMD_TORQUE, payload([2048] * 6)), short_frame(), None, good_frame((2060,) * 6)])
    f.connect()
    s0 = f.read_state(now=100.0)
    assert s0.training_ok and s0.values()[5] == 2000
    clk.t = 100.05
    s1 = f.read_state(now=100.05)   # cmd 98 reply -> parse error -> substitution of the previous frame
    assert not s1.all_valid and s1.usable and s1.any_substituted and s1.values() == s0.values()
    s2 = f.read_state(now=100.10)   # short checksum -> rejected by the strict channel
    assert not s2.all_valid and s2.usable and s2.any_substituted
    s3 = f.read_state(now=100.15)   # timeout
    assert not s3.all_valid and s3.usable
    s4 = f.read_state(now=100.20)   # 4th consecutive failure would exceed max_consecutive_substitutions=3, but this is a good frame
    assert s4.training_ok and s4.values() == [2060] * 6
    kinds = [e.kind for e in f.events]
    assert kinds.count("frame_error") == 3


def test_arm_requires_user_present_and_fresh_full_sample():
    f, bus, _ = make([good_frame(), short_frame()])
    f.connect()
    s = f.read_state(now=100.0)
    assert not f.arm(s, now=100.0, user_present=False).accepted
    assert ("set_torque", True) not in bus.calls
    s_weak = f.read_state(now=100.05)   # substituted (not training_ok)
    assert not f.arm(s_weak, now=100.05, user_present=True).accepted
    assert ("set_torque", True) not in bus.calls
    res = f.arm(s, now=100.1, user_present=True)
    assert res.accepted and f.state == "armed" and f.torque_on and ("set_torque", True) in bus.calls


def test_command_writes_only_guarded_targets():
    f, bus, _ = make([good_frame((2048,) * 6)])
    f.connect()
    s = f.read_state(now=100.0)
    assert f.arm(s, now=100.0, user_present=True).accepted
    r = f.command([5000, 2048, 2048, 2048, 2048, 2048], s, now=100.1)
    assert r.rejected_reason is None and r.sent[0] == 2148 and bus.calls[-1] == ("write_positions", list(r.sent))
    assert f.writes == 1
    r2 = f.command([float("nan")] * 6, s, now=100.2)
    assert r2.sent is None and f.writes == 1 and f.state == "armed"   # one-off rejection, not latching


def test_stale_observation_latches_a_stop_and_blocks_writes_until_cleared_and_rearmed():
    f, bus, _ = make([good_frame(), good_frame()])
    f.connect()
    s = f.read_state(now=100.0)
    f.arm(s, now=100.0, user_present=True)
    r = f.command([2100] * 6, s, now=101.0)   # 1.0 s old > max_observation_age 0.5
    assert r.rejected_reason.startswith("observation_stale") and f.state == "stopped" and f.writes == 0
    r2 = f.command([2100] * 6, s, now=100.1)
    assert r2.rejected_reason == "command_in_state_stopped" and f.writes == 0
    with pytest.raises(PermissionError):
        f.clear_stop(user_present=False)
    f.clear_stop(user_present=True)
    assert f.state == "connected" and not f.guard.seeded
    assert f.command([2100] * 6, s, now=100.1).rejected_reason == "command_in_state_connected"
    s2 = f.read_state(now=100.2)
    assert f.arm(s2, now=100.2, user_present=True).accepted
    assert f.command([2100] * 6, s2, now=100.25).rejected_reason is None and f.writes == 1


def test_consumer_clock_backwards_latches_stop_without_write():
    f, bus, _ = make([good_frame()])
    f.connect()
    s = f.read_state(now=100.0)
    f.arm(s, now=100.0, user_present=True)
    r = f.command([2100] * 6, s, now=99.9)
    assert r.rejected_reason.startswith("consumer_clock_before_sample") and f.state == "stopped" and f.writes == 0


def test_reconnect_clears_caches_seed_and_generation():
    """FR1-01 acceptance item 3: the wrapper's reconnect lifecycle resets validator and guard (proved with the fake bus)."""
    f, bus, clk = make([good_frame(), good_frame((0,) * 6)])
    g0 = f.connect()
    s = f.read_state(now=100.0)
    f.arm(s, now=100.0, user_present=True)
    assert f.guard.seeded and f.torque_on
    f.disconnect()
    assert f.state == "disconnected" and not f.guard.seeded and f.torque_on is False
    assert ("set_torque", False) in bus.calls and bus.calls[-1] == ("close",)
    g1 = f.connect()
    assert g1 > g0   # disconnect() and connect() each start a new generation
    clk.t = 100.1
    s_after = f.read_state(now=100.1)          # all-zero frame right after reconnect: must NOT be substituted from the old cache
    assert not s_after.usable and not s_after.any_substituted
    assert f.command([2100] * 6, s, now=100.1).rejected_reason == "command_in_state_connected"
    assert not f.arm(s, now=100.1, user_present=True).accepted   # pre-reconnect sample: generation mismatch
    assert f.events[-1].kind in ("arm_rejected",) or "generation" in (f.events[-1].detail or "")


def test_disconnect_can_leave_torque_untouched_when_asked():
    f, bus, _ = make([good_frame()])
    f.connect()
    s = f.read_state(now=100.0)
    f.arm(s, now=100.0, user_present=True)
    f.disconnect(disable_torque=False)
    assert ("set_torque", False) not in bus.calls


def test_consecutive_non_latching_rejections_eventually_stop():
    f, bus, _ = make([good_frame()], max_consecutive_rejections=2)
    f.connect()
    s = f.read_state(now=100.0)
    f.arm(s, now=100.0, user_present=True)
    assert f.command([float("inf")] * 6, s, now=100.05).rejected_reason == "non_finite_target" and f.state == "armed"
    assert f.command([float("inf")] * 6, s, now=100.06).rejected_reason == "non_finite_target" and f.state == "stopped"
