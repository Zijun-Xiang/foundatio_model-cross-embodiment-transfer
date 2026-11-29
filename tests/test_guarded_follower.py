"""M2 control chain through the REAL wrapper with FakeFrameBus fault injection (round 6: FR4-01/02/03/05/06; round 8: FR6-01/02/03/04; round 10: FR8-01/02/03/04).

Every scenario drives GuardedFollower's public entry points only (connect / read_state / arm / command /
stop / clear_stop / disconnect); faults are injected in the transport before or after it acted. No serial port.
"""
import inspect

import pytest

from nexarm_transfer import protocol as P
from nexarm_transfer.command_guard import CommandGuard, JointLimits
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.fake_bus import FakeClock, FakeFrameBus, delayed, good_frame, short_frame, wrong_cmd_frame
from nexarm_transfer.guarded_follower import GuardedFollower

G2000 = good_frame((2000,) * 6)


def make(replies=(), *, pending=(), fail=None, has_flush=True, clock=None, hooks=None, attribution=None, strict=False, **kw):
    clk = clock or FakeClock(100.0)
    bus = FakeFrameBus(replies, pending=pending, fail=fail, has_flush=has_flush, hooks=hooks, attribution_guarantee=attribution, strict=strict)
    f = GuardedFollower(bus, JOINT_NAMES, [JointLimits(n) for n in JOINT_NAMES], clock=clk,
                        validator_kwargs={"max_stale_s": 1.0}, guard_kwargs={"max_delta_per_tick": 100, "max_observation_age_s": 0.5}, **kw)
    return f, bus, clk


def armed(replies=(), **kw):
    """connect -> one good read (2000) -> arm. Returns (follower, bus, clock)."""
    f, bus, clk = make([G2000, *replies], **kw)
    f.connect()
    s = f.read_state()
    assert s.training_ok
    clk.advance(0.01)
    res = f.arm(user_present=True)
    assert res.accepted and f.state == "armed", res
    return f, bus, clk


def kinds(f):
    return [e.kind for e in f.events]


# ----------------------------------------------------------------------------- baseline lifecycle
def test_connect_does_not_touch_torque_and_reports_it_unknown():
    f, bus, _ = make()
    gen = f.connect()
    assert f.state == "connected" and f.torque == "unknown" and f.torque_on is None
    assert ("set_torque", True) not in bus.calls and ("set_torque", False) not in bus.calls
    assert bus.calls[:3] == [("open",), ("enter_bridge",), ("flush", 0)]
    assert gen == f.generation and not f.guard.seeded and f.session.endswith(f":{gen}")


def test_read_state_goes_through_strict_parser_and_owned_clock():
    f, bus, clk = make([good_frame(), wrong_cmd_frame(), short_frame(), None, good_frame((2060,) * 6)])
    f.connect()
    s0 = f.read_state()
    assert s0.training_ok and s0.values()[5] == 2000 and s0.t == 100.0 and s0.seq == 1 and s0.session == f.session
    clk.advance(0.05)
    s1 = f.read_state()           # cmd 98 reply -> parse error -> substitution of the previous frame
    assert not s1.all_valid and s1.usable and s1.any_substituted and s1.values() == s0.values()
    clk.advance(0.05)
    s2 = f.read_state()           # short checksum -> rejected by the strict channel
    assert not s2.all_valid and s2.usable and s2.any_substituted
    clk.advance(0.05)
    s3 = f.read_state()           # timeout -> flush afterwards
    assert not s3.all_valid and s3.usable and bus.calls[-1] == ("flush", 0)
    clk.advance(0.05)
    s4 = f.read_state()
    assert s4.training_ok and s4.values() == [2060] * 6 and s4.seq == 5
    assert kinds(f).count("frame_error") == 3


def test_arm_requires_user_present_and_a_healthy_full_read_of_this_session():
    f, bus, clk = make([good_frame(), short_frame()])
    f.connect()
    assert f.arm(user_present=True).reason == "no_read_in_session"
    f.read_state()
    assert not f.arm(user_present=False).accepted and ("set_torque", True) not in bus.calls
    clk.advance(0.05)
    f.read_state()                                  # substituted latest: not training_ok
    r = f.arm(user_present=True)
    assert not r.accepted and r.reason == "sample_not_fully_valid" and ("set_torque", True) not in bus.calls
    assert f.state == "connected"


def test_command_writes_only_guarded_targets_and_commits_after_the_write():
    f, bus, clk = armed()
    clk.advance(0.01)
    r = f.command([5000, 2000, 2000, 2000, 2000, 2000])
    assert r.rejected_reason is None and r.committed and r.sent[0] == 2100 and r.clamped[0] and r.rate_limited[0]
    assert bus.written == [list(r.sent)] and f.writes == 1 and f.guard.last_sent == r.sent
    clk.advance(0.01)
    r2 = f.command([float("nan")] * 6)
    assert r2.sent is None and r2.rejected_reason == "non_finite_target" and f.writes == 1 and f.state == "armed"


# ----------------------------------------------------------------------------- FR4-01 write transaction
def test_fr4_01_write_failure_before_the_wire_faults_and_drops_the_reference():
    """Reviewer repro: seed 2000, target 3000, write raises -> previously last_sent advanced to 2100 and the retry sent 2200."""
    f, bus, clk = armed([G2000], fail={"write_positions": OSError("port gone")})
    clk.advance(0.01)
    r = f.command([3000] * 6)
    assert r.sent is None and r.rejected_reason.startswith("write_io_error:OSError") and not r.committed
    assert bus.written == [] and f.writes == 0
    assert f.state == "fault" and not f.guard.seeded and f.guard.last_sent is None
    # a retry with the same target is refused: no reference, no permission to send
    clk.advance(0.01)
    assert f.command([3000] * 6).rejected_reason == "command_in_state_fault" and bus.written == []
    # explicit resync: clear, FRESH read, re-arm -> the first command is limited from the NEW measurement (2100, never 2200)
    f.clear_stop(user_present=True)
    assert f.state == "connected"
    assert f.arm(user_present=True).reason.startswith("no_read_after_boundary")
    clk.advance(0.01)
    assert f.read_state().training_ok
    clk.advance(0.01)
    assert f.arm(user_present=True).accepted
    clk.advance(0.01)
    r3 = f.command([3000] * 6)
    assert r3.committed and r3.sent == (2100,) * 6 and bus.written == [[2100] * 6] and f.writes == 1


def test_fr4_01_write_failure_after_the_wire_is_a_fault_with_unknown_delivery():
    f, bus, clk = armed(fail={"write_positions": (OSError("ack lost"), "after")})
    clk.advance(0.01)
    r = f.command([2050] * 6)
    assert bus.written == [[2050] * 6]                     # the bytes went out ...
    assert r.sent is None and not r.committed and f.writes == 0  # ... but the wrapper does not count it as a confirmed write
    assert "delivery unknown" in r.rejected_reason and f.state == "fault" and not f.guard.seeded
    assert any(e.kind == "fault" and "physical state unknown" in e.detail for e in f.events)


def test_fr4_01_successful_write_commits_exactly_the_candidate():
    f, bus, clk = armed()
    clk.advance(0.01)
    r = f.command([2050] * 6)
    assert r.committed and bus.written == [[2050] * 6] and f.guard.last_sent == (2050,) * 6 and f.writes == 1


def test_fr4_01_guard_level_propose_does_not_move_the_reference():
    g = CommandGuard([JointLimits(n) for n in JOINT_NAMES], max_delta_per_tick=100, max_observation_age_s=0.5)
    assert g.reset([2000] * 6, session="x:1", seq=1).accepted
    cand = g.propose([3000] * 6, 0.0, True)
    assert cand.sent == (2100,) * 6 and not cand.committed and g.last_sent == (2000,) * 6
    cand2 = g.propose([3000] * 6, 0.0, True)
    assert cand2.sent == (2100,) * 6                      # same answer: nothing moved
    done = g.commit(cand)
    assert done.committed and g.last_sent == (2100,) * 6
    with pytest.raises(ValueError):
        g.commit(g.propose([float("nan")] * 6, 0.0, True))   # rejected candidate
    g.invalidate()
    with pytest.raises(ValueError):
        g.commit(cand2)                                    # no seed any more


# ----------------------------------------------------------------------------- FR4-02 lifecycle exceptions
@pytest.mark.parametrize("method", ["open", "enter_bridge"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_fr4_02_open_or_enter_bridge_failure_leaves_a_clean_disconnected_wrapper(method, when):
    f, bus, _ = make(fail={method: (OSError("io"), when)})
    gen = f.connect()
    assert f.state == "disconnected" and f.fault_reason == "connect_io_error:OSError"
    assert ("close",) in bus.calls and not f.guard.seeded and f.latest_sample is None
    with pytest.raises(RuntimeError):
        f.read_state()
    gen2 = f.connect()                                      # idempotent recovery: a plain reconnect
    assert f.state == "connected" and gen2 > gen and f.fault_reason is None


@pytest.mark.parametrize("when", ["before", "after"])
def test_fr4_02_enable_failure_drops_the_seed_and_leaves_torque_unknown(when):
    f, bus, clk = make([G2000], fail={"set_torque": (OSError("enable"), when)})
    f.connect()
    f.read_state()
    clk.advance(0.01)
    r = f.arm(user_present=True)
    assert not r.accepted and r.reason.startswith("enable_torque_io_error")
    assert f.state == "fault" and not f.guard.seeded and f.torque == "unknown" and f.torque_on is None
    if when == "after":
        assert bus.torque is True                           # physically ON, and the wrapper does NOT claim OFF
    clk.advance(0.01)
    assert f.command([2050] * 6).rejected_reason == "command_in_state_fault" and bus.written == []
    f.disconnect()                                          # teardown still tries to disable and confirms it
    assert f.state == "disconnected" and f.torque == "known_off" and bus.torque is False


@pytest.mark.parametrize("method", ["set_torque", "exit_bridge", "close"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_fr4_02_disconnect_failures_still_invalidate_everything(method, when):
    f, bus, clk = armed()
    bus.fail = {method: (OSError("tear"), when)}
    clk.advance(0.01)
    complete = f.disconnect()
    assert not complete and f.state == "cleanup_pending" and not f.guard.seeded and f.latest_sample is None and f.validator.frames_seen == 0
    step = {"set_torque": "torque_off", "exit_bridge": "exit_bridge", "close": "close"}[method]
    assert step in f.cleanup_pending and f.fault_reason.startswith("cleanup_pending:")
    if method != "close":
        assert "close" in f.cleanup_pending and bus.is_open          # FR8-02: the channel is kept open until the dependent step succeeds
    if method == "set_torque":
        assert f.torque == "unknown" and (bus.torque is True if when == "before" else bus.torque is False)
    else:
        assert f.torque == "known_off" and bus.torque is False
    clk.advance(0.01)
    assert f.command([2050] * 6).rejected_reason == "command_in_state_cleanup_pending" and bus.written == []
    with pytest.raises(RuntimeError):
        f.connect()                                         # FR6-03: no new connection over a half-closed one
    with pytest.raises(RuntimeError):
        f.read_state()
    n = len(bus.calls)
    assert f.disconnect() is True and f.state == "disconnected" and f.cleanup_pending == {}
    assert bus.calls[n:] and f.torque == "known_off" and bus.torque is False and bus.bridge is False and not bus.is_open
    gen = f.connect()                                       # reconnect works and needs a new read + arm
    assert f.state == "connected" and f.session.endswith(f":{gen}")
    assert f.arm(user_present=True).reason == "no_read_in_session"


def test_fr4_02_no_command_can_slip_through_during_teardown():
    """A bus whose exit_bridge re-enters the wrapper (worst case) is refused: send permission is withdrawn first."""
    f, bus, clk = armed()
    seen = {}

    def hostile_exit():
        clk.advance(0.001)
        seen["r"] = f.command([2050] * 6)
        bus.bridge = False
        bus.calls.append(("exit_bridge",))

    bus.exit_bridge = hostile_exit
    clk.advance(0.01)
    f.disconnect()
    assert seen["r"].rejected_reason == "command_in_state_fault" and bus.written == []


def test_fr4_02_disconnect_without_disable_keeps_torque_known_on_honestly():
    f, bus, _ = armed()
    f.disconnect(disable_torque=False)
    assert ("set_torque", False) not in bus.calls and bus.torque is True
    assert f.torque == "known_on" and f.torque_on is True   # was: reported False while the device stayed ON


# ----------------------------------------------------------------------------- FR4-03 provenance and recovery boundary
def test_fr4_03_unhealthy_latest_read_blocks_commands_even_though_an_earlier_sample_was_valid():
    f, bus, clk = armed([None, None, None, None])
    for _ in range(4):                                       # four timeouts -> too_many_substitutions -> unusable
        clk.advance(0.01)
        s = f.read_state()
    assert not s.motion_ok and s.rejected == tuple(JOINT_NAMES)
    clk.advance(0.01)
    r = f.command([2050] * 6)
    assert r.rejected_reason.startswith("latest_read_unhealthy") and f.state == "stopped" and bus.written == []


def test_fr4_03_clear_stop_requires_a_new_full_read_after_the_boundary():
    f, bus, clk = armed([G2000])
    f.stop("test")
    f.clear_stop(user_present=True)
    n_enable = bus.calls.count(("set_torque", True))
    r = f.arm(user_present=True)
    assert not r.accepted and r.reason.startswith("no_read_after_boundary") and bus.calls.count(("set_torque", True)) == n_enable
    clk.advance(0.01)
    f.read_state()
    clk.advance(0.01)
    assert f.arm(user_present=True).accepted


def test_fr4_03_wrapper_entry_points_take_no_caller_sample():
    assert list(inspect.signature(GuardedFollower.command).parameters) == ["self", "target"]
    assert list(inspect.signature(GuardedFollower.arm).parameters) == ["self", "user_present"]
    assert list(inspect.signature(GuardedFollower.read_state).parameters) == ["self"]


def test_fr4_03_samples_from_another_follower_or_an_older_session_are_rejected_by_token():
    left, _, clk = armed()
    right, rbus, _ = armed([G2000], clock=clk)              # second frame answers the read after reconnect
    assert left.generation == right.generation            # same integer generation ...
    assert left.session != right.session                  # ... different tokens
    clk.advance(0.01)
    r = right.guard.propose_sample([2050] * 6, left.latest_sample, clk())
    assert r.rejected_reason.startswith("session_mismatch")
    old = right.latest_sample
    right.disconnect()
    right.connect()
    clk.advance(0.01)
    right.read_state()
    clk.advance(0.01)
    assert right.arm(user_present=True).accepted
    r2 = right.guard.propose_sample([2050] * 6, old, clk())
    assert r2.rejected_reason.startswith("session_mismatch") and rbus.written == []


def test_fr4_03_read_io_error_is_a_fault_not_a_silent_reuse_of_the_old_sample():
    f, bus, clk = armed()
    bus.fail = {"request_positions": OSError("rx")}
    clk.advance(0.01)
    assert f.read_state() is None
    assert f.state == "fault" and f.fault_reason.startswith("read_io_error:OSError") and not f.guard.seeded
    clk.advance(0.01)
    assert f.command([2050] * 6).rejected_reason == "command_in_state_fault" and bus.written == []


def test_fr4_03_stale_but_healthy_latest_sample_latches_by_age_policy():
    f, bus, clk = armed()
    clk.advance(1.0)                                         # 1.0 s > max_observation_age 0.5
    r = f.command([2050] * 6)
    assert r.rejected_reason.startswith("observation_stale") and f.state == "stopped" and bus.written == []


# ----------------------------------------------------------------------------- FR4-05 owned clock / read deadline / transport contract
def test_fr4_05_consumer_clock_going_backwards_is_a_fault_and_never_advances_the_reference():
    f, bus, clk = armed()
    clk.advance(0.4)
    assert f.command([2050] * 6).committed and f.guard.last_sent == (2050,) * 6
    clk.t = 100.1                                            # earlier than the consumed boundary 100.41
    r = f.command([2100] * 6)
    assert r.sent is None and r.rejected_reason.startswith("clock_non_monotonic")
    assert f.state == "fault" and f.guard.last_sent is None and bus.written == [[2050] * 6]


def test_fr4_05_late_reply_is_never_fresh_and_cannot_seed():
    f, bus, clk = make()
    bus.replies = [delayed(G2000, 2.0, clk)]
    f.connect()
    s = f.read_state()
    assert s.late and not s.training_ok and not s.motion_ok and s.t == 100.0 and clk() == 102.0
    assert s.age_or_reason(102.0)[1].startswith("sample_late")
    r = f.arm(user_present=True)
    assert not r.accepted and r.reason == "sample_not_fully_valid" and ("set_torque", True) not in bus.calls
    assert "late_read" in kinds(f) and bus.flushes >= 3     # connect, before the request, after the late reply


def test_fr4_05_residual_frames_are_flushed_on_connect_and_before_each_request():
    stale = good_frame((1234,) * 6)
    f, bus, clk = make([G2000], pending=[stale])
    f.connect()
    assert bus.pending == [] and ("flush", 1) in bus.calls   # connect flushed one residual frame
    s = f.read_state()
    assert s.values() == [2000] * 6                          # the real answer, not the residual one
    bus.pending.append(stale)                                # residual bytes arrive between two requests
    clk.advance(0.01)
    s2 = f.read_state()
    assert s2.values() != [1234] * 6 and ("flush", 1) in bus.calls[-3:]   # flushed before the request -> never attributed


def test_fr6_02_bus_without_flush_is_refused_unless_it_declares_isolation():
    with pytest.raises(ValueError):
        make([G2000], has_flush=False)
    with pytest.raises(ValueError):
        make([G2000], transport_contract="isolated_request_response")              # bus does not declare the guarantee
    f, bus, clk = make([G2000], has_flush=False, attribution="isolated_request_response", transport_contract="isolated_request_response")
    f.connect()
    assert "flush" not in kinds(f) and any("adapter-declared" in e.detail for e in f.events if e.kind == "connect")
    assert f.read_state().training_ok


def test_fr6_02_flush_failure_before_the_request_is_a_fault_not_a_seed():
    stale = good_frame((1234,) * 6)
    f, bus, clk = make([G2000], pending=[stale])
    f.connect()                                              # connect flush ok (clears the first residual)
    bus.pending.append(stale)
    bus.fail = {"flush": OSError("rx overrun")}
    clk.advance(0.01)
    assert f.read_state() is None
    assert f.state == "fault" and f.fault_reason == "input_flush_failed_before_request" and ("request_positions",) not in bus.calls
    assert f.arm(user_present=True).reason == "arm_in_state_fault" and bus.written == []
    f.clear_stop(user_present=True)
    clk.advance(0.01)
    s = f.read_state()                                       # flush works again: residual cleared, real answer read
    assert s.values() == [2000] * 6


def test_fr6_02_flush_failure_after_timeout_or_late_reply_is_a_fault():
    f, bus, clk = make([None, G2000])
    f.connect()
    bus.hooks = {("request_positions", "after"): lambda: bus.fail.update({"flush": OSError("after timeout")})}
    assert f.read_state() is None and f.fault_reason == "input_flush_failed_after_timeout"
    f2, bus2, clk2 = make()
    bus2.replies = [delayed(G2000, 2.0, clk2)]
    f2.connect()
    bus2.hooks = {("request_positions", "after"): lambda: bus2.fail.update({"flush": OSError("after late")})}
    assert f2.read_state() is None and f2.fault_reason == "input_flush_failed_after_late_read" and f2.latest_sample is None


def test_fr6_02_connect_flush_failure_is_a_failed_connect():
    f, bus, _ = make(fail={"flush": OSError("boom")})
    f.connect()
    assert f.state == "disconnected" and f.fault_reason.startswith("connect_io_error") and bus.bridge is False and not bus.is_open


@pytest.mark.parametrize("budget", [float("inf"), float("nan"), 0, -1, True, "0.1"])
def test_fr6_02_read_budget_must_be_finite_positive(budget):
    with pytest.raises(ValueError):
        make(read_budget_s=budget)


def test_fr4_05_clock_fault_during_read_is_latched():
    f, bus, clk = make([G2000, G2000])
    f.connect()
    f.read_state()
    clk.t = float("nan")
    assert f.read_state() is None and f.state == "fault" and f.fault_reason == "clock_non_finite"


# ----------------------------------------------------------------------------- FR4-06 malformed targets
@pytest.mark.parametrize("target, reason", [
    ("abc", "target_not_a_sequence"),
    (None, "target_not_a_sequence"),
    ({"a": 1}, "target_not_a_sequence"),
    ([2048] * 5, "dimension:5!=6"),
    (["2048"] * 6, "target_not_numeric"),
    ([True] * 6, "target_not_numeric"),
    ([float("inf")] * 6, "non_finite_target"),
])
def test_fr4_06_malformed_targets_are_structured_rejections_not_exceptions(target, reason):
    f, bus, clk = armed()
    clk.advance(0.01)
    r = f.command(target)
    assert r.sent is None and r.rejected_reason == reason and bus.written == [] and f.guard.last_sent == (2000,) * 6
    assert f.state == "armed" and f._consecutive_rejections == 1 and kinds(f)[-1] == "command_rejected"


def test_fr4_06_malformed_targets_count_toward_the_stop_threshold():
    f, bus, clk = armed(max_consecutive_rejections=3)
    for target in ("abc", ["x"] * 6, [2048] * 5):
        clk.advance(0.01)
        f.command(target)
    assert f.state == "stopped" and f._consecutive_rejections == 3 and bus.written == []
    assert f.command([2050] * 6).rejected_reason == "command_in_state_stopped"


def test_fr4_06_non_armed_branch_does_not_raise_on_garbage_either():
    f, bus, _ = make()
    f.connect()
    assert f.command("garbage").rejected_reason == "command_in_state_connected"
    assert f.command(None).rejected_reason == "command_in_state_connected"


# ----------------------------------------------------------------------------- FR6-01 in-flight boundaries (lifecycle calls while a transport call is outstanding)
def test_fr6_01_stop_and_clear_during_an_outstanding_read_discard_the_reply():
    f, bus, clk = armed()
    clk.advance(0.01)
    seq_before = f.validator.frames_seen

    seen = {}

    def crossing():
        clk.advance(0.01)
        f.stop("stop during in-flight read")
        seen["clear_inside"] = f.clear_stop(user_present=True)          # refused while the read is outstanding
        clk.advance(0.01)

    bus.hooks = {("request_positions", "after"): crossing}
    bus.replies = [good_frame((1234,) * 6)]
    assert f.read_state() is None                            # reply from before the boundary never becomes a sample
    assert seen["clear_inside"] is False and f.state == "stopped"
    assert f.validator.frames_seen == seq_before and "stale_reply_discarded" in kinds(f)
    assert f.clear_stop(user_present=True) is True and f.latest_sample is None
    assert f.arm(user_present=True).reason.startswith("no_read_after_boundary") and bus.written == []
    clk.advance(0.01)
    bus.replies = [G2000]
    assert f.read_state().training_ok and f.arm(user_present=True).accepted   # a NEW read after the boundary is required


def test_fr6_01_disconnect_and_reconnect_during_an_outstanding_read_discard_the_reply():
    f, bus, clk = armed()
    clk.advance(0.01)
    s0 = f.session

    seen = {}

    def crossing():
        clk.advance(0.01)
        seen["disc"] = f.disconnect(disable_torque=False)                 # deferred until this read returns
        try:
            f.connect()
            seen["connect_inside"] = "allowed"
        except RuntimeError:
            seen["connect_inside"] = "refused"
        clk.advance(0.01)

    bus.hooks = {("request_positions", "after"): crossing}
    bus.replies = [good_frame((1234,) * 6)]
    assert f.read_state() is None and seen == {"disc": False, "connect_inside": "refused"}
    assert f.state == "disconnected" and f.validator.frames_seen == 0 and f.latest_sample is None
    f.connect()
    assert f.session != s0 and f.arm(user_present=True).reason == "no_read_in_session" and bus.written == []


def test_fr6_01_enable_completing_after_a_stop_never_arms():
    f, bus, clk = make([G2000])
    f.connect()
    f.read_state()
    clk.advance(0.01)
    bus.hooks = {("set_torque", "after"): lambda: f.stop("stop while the enable call returns")}
    r = f.arm(user_present=True)
    assert not r.accepted and r.reason.startswith("boundary_during_enable:state=stopped")
    assert f.state == "stopped" and not f.guard.seeded
    assert f.torque == "known_on" and bus.torque is True     # delivered, honestly recorded, but no permission to send
    clk.advance(0.01)
    assert f.command([2050] * 6).rejected_reason == "command_in_state_stopped" and bus.written == []


def test_fr6_01_enable_completing_after_a_disconnect_leaves_torque_unknown():
    f, bus, clk = make([G2000])
    f.connect()
    f.read_state()
    clk.advance(0.01)
    seen = {}
    bus.hooks = {("set_torque", "after"): lambda: seen.update(inner=f.disconnect(), state=f.state)}   # disconnect requested INSIDE the outstanding enable
    r = f.arm(user_present=True)
    assert seen["inner"] is False and seen["state"] == "cleanup_pending"           # FR8-03: not 'complete' while the enable is in flight
    assert not r.accepted and f.state == "disconnected" and f.torque == "known_off" and bus.torque is False   # cleanup ran AFTER the enable returned
    assert [c for c in bus.calls if c[0] == "set_torque"] == [("set_torque", True), ("set_torque", False)]


def test_fr6_01_write_completing_after_a_stop_is_cancelled_not_committed():
    f, bus, clk = armed()
    clk.advance(0.01)
    bus.hooks = {("write_positions", "after"): lambda: f.stop("stop while the write call returns")}
    r = f.command([2050] * 6)
    assert bus.written == [[2050] * 6]                         # the bytes left
    assert r.sent is None and not r.committed and r.rejected_reason.startswith("cancelled_after_write:bytes_sent;state=stopped")
    assert f.writes == 0 and f.writes_unconfirmed == 1 and f.state == "stopped" and not f.guard.seeded
    f.clear_stop(user_present=True)
    assert f.arm(user_present=True).reason.startswith("no_read_after_boundary")   # the moved position must be re-read


def test_fr6_01_reentrant_entry_points_are_refused_while_io_is_outstanding():
    f, bus, clk = armed([G2000])
    seen = {}

    def reenter():
        seen["read"] = f.read_state()
        seen["arm"] = f.arm(user_present=True)
        seen["cmd"] = f.command([2050] * 6)

    bus.hooks = {("request_positions", "after"): reenter}
    clk.advance(0.01)
    s = f.read_state()
    assert s is not None and s.training_ok                    # the outer read itself completes normally
    assert seen["read"] is None and seen["arm"].reason == "arm_in_state_armed" and seen["cmd"].rejected_reason == "reentrant_call_refused"
    assert bus.written == [] and f.writes == 0 and "reentrant_read_refused" in kinds(f)


def test_fr6_01_epoch_advances_on_every_boundary():
    f, bus, clk = make([G2000])
    e0 = f.epoch
    f.connect()
    e1 = f.epoch
    f.read_state()
    f.stop("x")
    e2 = f.epoch
    f.clear_stop(user_present=True)
    e3 = f.epoch
    f.disconnect()
    assert e0 < e1 < e2 < e3 < f.epoch


# ----------------------------------------------------------------------------- FR6-03 cleanup retry
def test_fr6_03_partial_connect_with_failing_close_stays_cleanup_pending_until_retried():
    f, bus, _ = make(fail={"enter_bridge": (OSError("bridge"), "after"), "close": OSError("close")})
    f.connect()
    assert f.state == "cleanup_pending" and f.cleanup_pending == {"close": "OSError"} and f.fault_reason.startswith("cleanup_pending")
    assert bus.bridge is False and bus.is_open                 # exit_bridge was retried and worked; the port is still open
    with pytest.raises(RuntimeError):
        f.connect()
    n = len(bus.calls)
    assert f.disconnect() is True and f.state == "disconnected" and not bus.is_open
    assert ("close",) in bus.calls[n:] and ("exit_bridge",) not in bus.calls[n:]      # only the pending step (plus the torque-off confirmation) is retried
    assert f.connect() == f.generation and f.state == "connected"


def test_fr6_03_combined_teardown_failures_are_retried_step_by_step():
    f, bus, clk = armed()
    bus.fail = {"set_torque": OSError("t"), "exit_bridge": OSError("b"), "close": OSError("c")}
    assert f.disconnect() is False
    assert f.state == "cleanup_pending" and set(f.cleanup_pending) == {"torque_off", "exit_bridge", "close"}
    assert f.torque == "unknown" and bus.torque is True and bus.bridge is True and bus.is_open
    assert f.command([2050] * 6).rejected_reason == "command_in_state_cleanup_pending"
    n = len(bus.calls)
    # strict dependency chain: torque-off first (succeeds now), then exit-bridge (its one-shot fault fires), then close (its one-shot fault)
    assert f.disconnect() is False and f.torque == "known_off" and bus.torque is False and set(f.cleanup_pending) == {"exit_bridge", "close"}
    assert f.disconnect() is False and not bus.bridge and f.cleanup_pending == {"close": "OSError"}
    assert f.disconnect() is True
    assert [c for c in bus.calls[n:] if c[0] in ("set_torque", "exit_bridge", "close")] == [("set_torque", False), ("exit_bridge",), ("close",)]
    assert f.state == "disconnected" and not bus.is_open and f.cleanup_attempts == 4


def test_fr6_03_second_disconnect_retries_only_what_is_pending():
    f, bus, clk = armed()
    bus.fail = {"close": OSError("c")}
    f.disconnect()
    assert f.cleanup_pending == {"close": "OSError"} and f.torque == "known_off" and bus.bridge is False
    n = len(bus.calls)
    f.disconnect()
    assert bus.calls[n:] == [("close",)] and f.state == "disconnected"


# ----------------------------------------------------------------------------- FR6-04 huge integers and raising iterables
def test_fr6_04_overflowing_integers_are_structured_rejections_that_count():
    f, bus, clk = armed(max_consecutive_rejections=3)
    for i in range(3):
        clk.advance(0.01)
        r = f.command([10 ** 400] * 6)
        assert r.sent is None and r.rejected_reason == "target_not_convertible:OverflowError"
    assert f.state == "stopped" and f._consecutive_rejections == 3 and bus.written == [] and f.guard.last_sent is None


def test_fr6_04_raising_iterable_is_a_structured_rejection():
    def gen():
        yield 2000
        raise RuntimeError("sensor died")

    f, bus, clk = armed()
    clk.advance(0.01)
    r = f.command(gen())
    assert r.rejected_reason == "target_not_a_sequence:RuntimeError" and f.state == "armed" and bus.written == []


# ----------------------------------------------------------------------------- FR8-01 isolation survives old I/O errors
def _teardown_fails(bus):
    bus.fail.update({"set_torque": OSError("t"), "exit_bridge": OSError("b"), "close": OSError("c")})


@pytest.mark.parametrize("strict", [False, True])
def test_fr8_01_failed_cleanup_inside_an_outstanding_read_is_not_overwritten_by_the_discard_flush_fault(strict):
    f, bus, clk = armed(strict=strict)
    inner = {}

    def incomplete_disconnect():
        _teardown_fails(bus)
        inner["result"] = f.disconnect()
        inner["state"] = f.state
        bus.fail["flush"] = OSError("flush after discard")

    bus.hooks = {("request_positions", "after"): incomplete_disconnect}
    bus.replies = [good_frame((1234,) * 6)]
    clk.advance(0.01)
    assert f.read_state() is None
    assert inner["result"] is False and inner["state"] == "cleanup_pending"
    assert f.state == "cleanup_pending" and set(f.cleanup_pending) >= {"torque_off", "exit_bridge"} and f.validator.frames_seen == 0
    assert f.clear_stop(user_present=True) is False and f.state == "cleanup_pending"          # no bypass
    assert f.arm(user_present=True).reason == "arm_in_state_cleanup_pending"
    assert f.command([2050] * 6).rejected_reason == "command_in_state_cleanup_pending" and bus.written == []
    with pytest.raises(RuntimeError):
        f.read_state()
    bus.fail.clear()
    assert f.disconnect() is True and f.state == "disconnected" and not bus.is_open and f.torque == "known_off"
    f.connect()
    bus.replies = [G2000]
    clk.advance(0.01)
    assert f.read_state().training_ok and f.arm(user_present=True).accepted
    clk.advance(0.01)
    assert f.command([3000] * 6).sent == (2100,) * 6                                           # first command limited from the NEW seed


@pytest.mark.parametrize("op", ["read", "enable", "write"])
def test_fr8_01_old_io_exception_after_a_failed_teardown_keeps_cleanup_pending(op):
    f, bus, clk = armed()
    if op == "enable":
        f.stop("prepare")
        f.clear_stop(user_present=True)
        bus.replies = [G2000]
        clk.advance(0.01)
        f.read_state()
    method = {"read": "request_positions", "enable": "set_torque", "write": "write_positions"}[op]

    def teardown_then_raise():
        _teardown_fails(bus)
        f.disconnect()
        raise OSError("outstanding IO failed after teardown")

    bus.hooks = {(method, "after"): teardown_then_raise}
    bus.replies = [G2000]
    clk.advance(0.01)
    if op == "read":
        assert f.read_state() is None
    elif op == "enable":
        assert not f.arm(user_present=True).accepted
    else:
        r = f.command([2050] * 6)
        assert r.sent is None
    assert f.state == "cleanup_pending" and f.cleanup_pending                                   # the old op's error did not make an ordinary fault
    assert f.clear_stop(user_present=True) is False
    assert f.arm(user_present=True).reason == "arm_in_state_cleanup_pending" and f.writes == 0
    assert "io_error_in_isolation" in kinds(f) or "deferred_disconnect_running" in kinds(f)


def test_fr8_01_successful_disconnect_inside_a_read_is_not_revived_by_the_discard_flush():
    f, bus, clk = armed(strict=True)
    bus.hooks = {("request_positions", "after"): lambda: f.disconnect()}
    bus.replies = [good_frame((1234,) * 6)]
    clk.advance(0.01)
    assert f.read_state() is None
    assert f.state == "disconnected" and not bus.is_open and "flush_skipped" in kinds(f)      # no flush on the closed channel
    assert f.clear_stop(user_present=True) is False and f.state == "disconnected"
    with pytest.raises(RuntimeError):
        f.read_state()


def test_fr8_01_disconnect_during_the_pre_request_flush_issues_no_request():
    f, bus, clk = armed(strict=True)
    bus.hooks = {("flush", "after"): lambda: f.disconnect()}
    clk.advance(0.01)
    n_req = bus.calls.count(("request_positions",))
    assert f.read_state() is None
    assert bus.calls.count(("request_positions",)) == n_req and f.state == "disconnected" and "read_abandoned" in kinds(f)


# ----------------------------------------------------------------------------- FR8-02 dependency-aware cleanup on a strict channel
@pytest.mark.parametrize("method", ["set_torque", "exit_bridge"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_fr8_02_dependent_step_failure_keeps_the_channel_for_retry(method, when):
    f, bus, clk = armed(strict=True)
    bus.fail = {method: (OSError("x"), when)}
    assert f.disconnect() is False and f.state == "cleanup_pending" and bus.is_open                   # close deferred
    assert "close" in f.cleanup_pending and f.cleanup_pending["close"].startswith("deferred")
    assert f.disconnect() is True and f.state == "disconnected" and not bus.is_open and f.torque == "known_off" and bus.torque is False
    assert not any(c[0].endswith("refused_closed_or_no_bridge") for c in bus.calls)                   # never talked to a closed port


def test_fr8_02_persistent_torque_off_failure_needs_force_close_and_manual_recovery():
    f, bus, clk = armed(strict=True)
    bus.fail = {"set_torque": OSError("t")}
    assert f.disconnect() is False
    bus.fail = {"set_torque": OSError("t again")}
    assert f.disconnect() is False and bus.is_open and f.cleanup_attempts == 2
    bus.fail = {"set_torque": OSError("t forever")}
    assert f.disconnect(force_close=True) is False
    assert f.state == "manual_recovery" and not bus.is_open and f.torque == "unknown" and f.manual_recovery_note
    with pytest.raises(RuntimeError):
        f.connect()
    assert f.disconnect() is False                                                                   # nothing more the software can do
    with pytest.raises(PermissionError):
        f.acknowledge_manual_recovery(user_present=False)
    f.acknowledge_manual_recovery(user_present=True)
    assert f.state == "disconnected"
    f.connect()
    assert f.state == "connected"


# ----------------------------------------------------------------------------- FR8-03 disconnect while an enable is outstanding
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("when", ["before", "after"])
def test_fr8_03_disconnect_inside_an_outstanding_enable_is_deferred_and_completed_afterwards(strict, when):
    f, bus, clk = make([G2000], strict=strict)
    f.connect()
    f.read_state()
    clk.advance(0.01)
    inner = {}
    bus.hooks = {("set_torque", when): lambda: inner.update(result=f.disconnect(), state=f.state, pending=dict(f.cleanup_pending))}
    r = f.arm(user_present=True)
    assert inner["result"] is False and inner["state"] == "cleanup_pending" and inner["pending"] == {"outstanding_io": "enable"}
    assert not r.accepted and f.state == "disconnected" and f.torque == "known_off" and bus.torque is False and not bus.is_open
    n = len(bus.calls)
    assert f.disconnect() is True and bus.calls[n:] == []                                            # idempotent, nothing hidden


def test_fr8_03_disconnect_inside_an_outstanding_write_defers_and_reports_the_bytes():
    f, bus, clk = armed(strict=True)
    clk.advance(0.01)
    bus.hooks = {("write_positions", "after"): lambda: f.disconnect()}
    r = f.command([2050] * 6)
    assert bus.written == [[2050] * 6] and r.rejected_reason.startswith("cancelled_after_write:bytes_sent;state=disconnected")
    assert f.state == "disconnected" and f.writes == 0 and f.writes_unconfirmed == 1 and f.torque == "known_off"


# ----------------------------------------------------------------------------- FR8-04 cancel during connect
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("hook", [("open", "after"), ("enter_bridge", "before"), ("enter_bridge", "after"), ("flush", "after")])
def test_fr8_04_disconnect_during_connect_cancels_it(strict, hook):
    f, bus, _ = make([G2000], strict=strict)
    inner = {}
    bus.hooks = {hook: lambda: inner.update(result=f.disconnect(), state=f.state)}
    gen = f.connect()
    assert inner["result"] is False and inner["state"] == "cleanup_pending"
    assert f.state == "disconnected" and not bus.is_open and not bus.bridge and "connect_cancelled" in kinds(f)
    assert f.resources == {"open": "closed", "bridge": "off"}
    with pytest.raises(RuntimeError):
        f.read_state()
    gen2 = f.connect()
    assert f.state == "connected" and gen2 > gen and bus.is_open and bus.bridge


def test_fr8_04_connect_and_clear_stop_are_refused_while_io_is_outstanding():
    f, bus, clk = armed()
    seen = {}

    def reenter():
        try:
            f.connect()
            seen["connect"] = "allowed"
        except RuntimeError:
            seen["connect"] = "refused"
        f.stop("during io")
        seen["clear"] = f.clear_stop(user_present=True)

    bus.hooks = {("request_positions", "after"): reenter}
    bus.replies = [G2000]
    clk.advance(0.01)
    f.read_state()
    assert seen == {"connect": "refused", "clear": False} and f.state == "stopped"


# ----------------------------------------------------------------------------- FR10-01 torque commit ordering across a reconnect
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("prior", ["known_off_after_reconnect", "unknown_fresh", "known_on_then_stop"])
@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("raises", [False, True])
def test_fr10_01_enable_cannot_leave_the_device_on_behind_a_stale_known_off(strict, prior, when, raises):
    f, bus, clk = make([G2000, G2000, G2000], strict=strict)
    f.connect()
    if prior == "known_off_after_reconnect":
        f.read_state()
        clk.advance(0.01)
        assert f.arm(user_present=True).accepted
        assert f.disconnect() is True and f.torque == "known_off" and bus.torque is False
        f.connect()
    elif prior == "known_on_then_stop":
        f.read_state()
        clk.advance(0.01)
        assert f.arm(user_present=True).accepted
        f.stop("x")
        assert f.clear_stop(user_present=True) is True and f.torque == "known_on"
    clk.advance(0.01)
    f.read_state()
    clk.advance(0.01)
    inner = {}

    def hook():
        inner["result"] = f.disconnect()
        inner["torque_seen_by_cleanup_request"] = f.torque
        if raises:
            raise OSError("enable failed after the disconnect request")

    bus.hooks = {("set_torque", when): hook}
    r = f.arm(user_present=True)
    assert not r.accepted and inner["result"] is False and inner["torque_seen_by_cleanup_request"] == "unknown"   # the old known_off was withdrawn
    assert f.state == "disconnected" and f.torque == "known_off" and bus.torque is False                        # the deferred cleanup DID send torque-off
    assert f.cleanup_pending == {} and f.guard.seeded is False
    n = len(bus.calls)
    assert f.disconnect() is True and bus.calls[n:] == []
    assert [c for c in bus.calls if c[0] == "set_torque"][-1] == ("set_torque", False)
    assert f.arm(user_present=True).reason == "arm_in_state_disconnected" and f.command([2050] * 6).rejected_reason == "command_in_state_disconnected"


# ----------------------------------------------------------------------------- reconnect lifecycle (FR1-01 item 3 kept)
def test_reconnect_clears_caches_seed_and_session():
    f, bus, clk = armed([good_frame((0,) * 6)])
    g0, s0 = f.generation, f.session
    f.disconnect()
    assert f.state == "disconnected" and not f.guard.seeded and f.torque == "known_off" and bus.calls[-1] == ("close",)
    g1 = f.connect()
    assert g1 > g0 and f.session != s0
    clk.advance(0.1)
    s_after = f.read_state()                                 # all-zero frame right after reconnect: no substitution from the old cache
    assert not s_after.usable and not s_after.any_substituted and s_after.seq == 1
    assert f.arm(user_present=True).reason == "sample_not_fully_valid"


def test_consecutive_non_latching_rejections_eventually_stop():
    f, bus, clk = armed(max_consecutive_rejections=2)
    clk.advance(0.01)
    assert f.command([float("inf")] * 6).rejected_reason == "non_finite_target" and f.state == "armed"
    clk.advance(0.01)
    assert f.command([float("inf")] * 6).rejected_reason == "non_finite_target" and f.state == "stopped"


def test_bad_configuration_rejected():
    with pytest.raises(ValueError):
        make(max_consecutive_rejections=0)
    with pytest.raises(ValueError):
        make(read_budget_s=0)
    with pytest.raises(ValueError):
        GuardedFollower(FakeFrameBus(), JOINT_NAMES, [JointLimits("a")])


def test_protocol_frames_used_here_are_what_the_strict_parser_expects():
    assert P.parse_position_reply(good_frame())[1] is None
    assert P.parse_position_reply(short_frame())[1] == P.FrameError.LEGACY_SHORT_CHECKSUM_REJECTED
