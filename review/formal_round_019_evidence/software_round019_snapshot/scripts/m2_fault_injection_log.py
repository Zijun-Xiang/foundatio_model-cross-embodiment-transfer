"""Round 6/8/10/12 evidence: FR4-01..06, FR6-01..04, FR8-01..04 and FR10-01 fault injection through the REAL GuardedFollower call chain, logged (no serial port).

Each scenario drives the wrapper's public entry points only (connect / read_state / arm / command / stop /
clear_stop / disconnect) against FakeFrameBus with a fault injected BEFORE or AFTER the transport acted, and
records: the wrapper's event log, every transport call, the physical torque state the fake device holds, the
wrapper's state / torque accounting / guard reference, and the assertion the scenario is meant to prove.

Out: outputs/m2/fault_injection_round12.json  (exit 1 if any scenario's expectation fails)

Scope: software only. The physical stop policy (hold / torque off / gravity support) is NOT decided here.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nexarm_transfer.command_guard import JointLimits  # noqa: E402
from nexarm_transfer.fake_bus import FakeFrameBus as _FB  # noqa: E402,F401
from nexarm_transfer.contracts import JOINT_NAMES  # noqa: E402
from nexarm_transfer.fake_bus import FakeClock, FakeFrameBus, delayed, good_frame  # noqa: E402
from nexarm_transfer.guarded_follower import GuardedFollower  # noqa: E402

OUT = ROOT / "outputs" / "m2" / "fault_injection_round12.json"
G2000 = good_frame((2000,) * 6)


def make(replies=(), *, pending=(), fail=None, clock=None, strict=False, **kw):
    clk = clock or FakeClock(100.0)
    bus = FakeFrameBus(replies, pending=pending, fail=fail, strict=strict)
    f = GuardedFollower(bus, JOINT_NAMES, [JointLimits(n) for n in JOINT_NAMES], clock=clk,
                        validator_kwargs={"max_stale_s": 1.0}, guard_kwargs={"max_delta_per_tick": 100, "max_observation_age_s": 0.5}, **kw)
    return f, bus, clk


def armed(replies=(), **kw):
    f, bus, clk = make([G2000, *replies], **kw)
    f.connect()
    f.read_state()
    clk.advance(0.01)
    assert f.arm(user_present=True).accepted
    return f, bus, clk


def snapshot(f: GuardedFollower, bus: FakeFrameBus) -> dict:
    return {
        "state": f.state, "torque_accounting": f.torque, "physical_torque_in_fake_device": bus.torque, "fault_reason": f.fault_reason,
        "guard_seeded": f.guard.seeded, "guard_reference": f.guard.last_sent, "session": f.session, "confirmed_writes": f.writes,
        "bytes_written_by_transport": bus.written, "consecutive_rejections": f._consecutive_rejections,
    }


def record(name: str, finding: str, steps: list, f: GuardedFollower, bus: FakeFrameBus, expectation: str, ok: bool) -> dict:
    return {
        "scenario": name, "finding": finding, "steps": steps, "expectation": expectation, "ok": bool(ok),
        "final": snapshot(f, bus), "wrapper_events": [asdict(e) for e in f.events], "transport_calls": [list(map(str, c)) for c in bus.calls],
    }


def main() -> int:
    results = []

    # ------------------------------------------------------------------ FR4-01
    f, bus, clk = armed([G2000], fail={"write_positions": OSError("port gone")})
    steps = ["armed with seed 2000", "command 3000 -> candidate 2100, write raises BEFORE the wire"]
    clk.advance(0.01)
    r1 = f.command([3000] * 6)
    steps.append(f"result: {r1.rejected_reason}; retry -> {f.command([3000] * 6).rejected_reason}")
    f.clear_stop(user_present=True)
    steps.append(f"clear_stop; arm without a new read -> {f.arm(user_present=True).reason}")
    clk.advance(0.01)
    f.read_state()
    clk.advance(0.01)
    steps.append(f"fresh read 2000; arm -> accepted={f.arm(user_present=True).accepted}")
    clk.advance(0.01)
    r3 = f.command([3000] * 6)
    steps.append(f"command 3000 -> sent {r3.sent}")
    results.append(record("FR4-01 write fails before the wire", "FR4-01", steps, f, bus,
                          "no bytes written, reference dropped, state fault; after resync the first command is 2100 (never 2200)",
                          r1.sent is None and bus.written == [[2100] * 6] and r3.sent == (2100,) * 6 and f.writes == 1))

    f, bus, clk = armed(fail={"write_positions": (OSError("ack lost"), "after")})
    clk.advance(0.01)
    r = f.command([2050] * 6)
    results.append(record("FR4-01 write fails after the wire", "FR4-01", ["armed 2000", f"command 2050 -> {r.rejected_reason}"], f, bus,
                          "bytes left the transport but the write is NOT counted, reference dropped, fault with delivery unknown",
                          bus.written == [[2050] * 6] and f.writes == 0 and f.state == "fault" and not f.guard.seeded))

    f, bus, clk = armed()
    clk.advance(0.01)
    r = f.command([2050] * 6)
    results.append(record("FR4-01 successful write commits", "FR4-01", ["armed 2000", f"command 2050 -> committed={r.committed}"], f, bus,
                          "exactly the candidate is written and becomes the reference", r.committed and f.guard.last_sent == (2050,) * 6 and f.writes == 1))

    # ------------------------------------------------------------------ FR4-02
    for method in ("open", "enter_bridge"):
        for when in ("before", "after"):
            f, bus, clk = make(fail={method: (OSError("io"), when)})
            g = f.connect()
            steps = [f"connect with {method} raising {when} -> state {f.state}, fault {f.fault_reason}"]
            g2 = f.connect()
            steps.append(f"reconnect -> state {f.state}, generation {g}->{g2}")
            results.append(record(f"FR4-02 {method} raises {when}", "FR4-02", steps, f, bus,
                                  "failed connect leaves a clean disconnected wrapper; plain reconnect recovers with a new session",
                                  f.state == "connected" and g2 > g and not f.guard.seeded))
    for when in ("before", "after"):
        f, bus, clk = make([G2000], fail={"set_torque": (OSError("enable"), when)})
        f.connect()
        f.read_state()
        clk.advance(0.01)
        r = f.arm(user_present=True)
        steps = [f"arm with enable raising {when} -> {r.reason}; torque accounting {f.torque}; physical {bus.torque}"]
        clk.advance(0.01)
        steps.append(f"command -> {f.command([2050] * 6).rejected_reason}")
        f.disconnect()
        steps.append(f"disconnect -> torque {f.torque}, physical {bus.torque}")
        results.append(record(f"FR4-02 enable raises {when}", "FR4-02", steps, f, bus,
                              "seed dropped, state fault, torque unknown (never claimed OFF); teardown confirms OFF",
                              not r.accepted and bus.written == [] and f.torque == "known_off" and bus.torque is False))
    for method in ("set_torque", "exit_bridge", "close"):
        for when in ("before", "after"):
            f, bus, clk = armed()
            bus.fail = {method: (OSError("tear"), when)}
            clk.advance(0.01)
            d1 = f.disconnect()
            st1, pend1, tq1 = f.state, dict(f.cleanup_pending), f.torque
            steps = [f"armed; disconnect with {method} raising {when} -> complete={d1}, state {st1}, pending {pend1}, torque {tq1}, physical {bus.torque}"]
            clk.advance(0.01)
            steps.append(f"command -> {f.command([2050] * 6).rejected_reason}")
            ok = not d1 and st1 == "cleanup_pending" and not f.guard.seeded and f.validator.frames_seen == 0 and bus.written == []
            ok = ok and (tq1 == "unknown" if method == "set_torque" else tq1 == "known_off")
            d2 = f.disconnect()
            steps.append(f"second disconnect -> complete={d2}, state {f.state}, torque {f.torque}, physical {bus.torque}, bridge {bus.bridge}, open {bus.is_open}")
            if not d2:
                d2 = f.disconnect()
                steps.append(f"third disconnect (deferred close's one-shot fault consumed) -> complete={d2}, state {f.state}")
            ok = ok and d2 and f.state == "disconnected" and f.torque == "known_off" and not bus.is_open and not bus.bridge
            results.append(record(f"FR4-02 disconnect {method} raises {when}", "FR4-02/FR6-03", steps, f, bus,
                                  "send permission withdrawn and everything invalidated; the failed step stays pending (torque unknown when the disable was not confirmed) until a further disconnect() confirms it", ok))
    f, bus, clk = armed()
    f.disconnect(disable_torque=False)
    results.append(record("FR4-02 disconnect without disable", "FR4-02", [f"torque accounting {f.torque}, physical {bus.torque}"], f, bus,
                          "wrapper keeps known_on instead of claiming OFF", f.torque == "known_on" and bus.torque is True))

    # ------------------------------------------------------------------ FR4-03
    f, bus, clk = armed([None, None, None, None])
    steps = ["armed with a valid sample at t=100"]
    for _ in range(4):
        clk.advance(0.01)
        s = f.read_state()
    steps.append(f"4 timeouts -> latest usable={s.usable} rejected={list(s.rejected)}")
    clk.advance(0.01)
    r = f.command([2050] * 6)
    steps.append(f"command -> {r.rejected_reason}, state {f.state}")
    results.append(record("FR4-03 unhealthy latest read", "FR4-03", steps, f, bus, "command refused and stop latched; the old valid sample cannot be passed in",
                          r.sent is None and f.state == "stopped" and bus.written == []))

    f, bus, clk = armed([G2000])
    f.stop("test")
    f.clear_stop(user_present=True)
    r = f.arm(user_present=True)
    steps = [f"stop; clear_stop; arm without new read -> {r.reason}"]
    clk.advance(0.01)
    f.read_state()
    clk.advance(0.01)
    steps.append(f"fresh read; arm -> accepted={f.arm(user_present=True).accepted}")
    results.append(record("FR4-03 recovery boundary", "FR4-03", steps, f, bus, "arm needs a full read AFTER the stop boundary", not r.accepted and f.state == "armed"))

    left, _, clk = armed()
    right, rbus, _ = armed([G2000], clock=clk)
    clk.advance(0.01)
    r = right.guard.propose_sample([2050] * 6, left.latest_sample, clk())
    old = right.latest_sample
    right.disconnect()
    right.connect()
    clk.advance(0.01)
    right.read_state()
    clk.advance(0.01)
    right.arm(user_present=True)
    r2 = right.guard.propose_sample([2050] * 6, old, clk())
    results.append(record("FR4-03 foreign and stale-session samples", "FR4-03",
                          [f"left/right generation {left.generation}/{right.generation}, sessions {left.session} / {right.session}", f"right guard offered left sample -> {r.rejected_reason}", f"right guard offered pre-reconnect sample -> {r2.rejected_reason}"],
                          right, rbus, "same integer generation, different tokens: both rejected, nothing written",
                          r.rejected_reason.startswith("session_mismatch") and r2.rejected_reason.startswith("session_mismatch") and rbus.written == []))

    f, bus, clk = armed()
    bus.fail = {"request_positions": OSError("rx")}
    clk.advance(0.01)
    s = f.read_state()
    clk.advance(0.01)
    results.append(record("FR4-03 read I/O error", "FR4-03", [f"read -> {s}, state {f.state}, fault {f.fault_reason}", f"command -> {f.command([2050] * 6).rejected_reason}"], f, bus,
                          "read exception is a latched fault, not a silent reuse of the old sample", f.state == "fault" and bus.written == []))

    # ------------------------------------------------------------------ FR4-05
    f, bus, clk = armed()
    clk.advance(0.4)
    r1 = f.command([2050] * 6)
    clk.t = 100.1
    r2 = f.command([2100] * 6)
    results.append(record("FR4-05 consumer clock goes backwards", "FR4-05", [f"command at 100.41 -> committed={r1.committed}", f"clock set to 100.1; command -> {r2.rejected_reason}"], f, bus,
                          "non-monotonic owned clock is a fault; reference dropped; nothing more written", r2.sent is None and f.state == "fault" and bus.written == [[2050] * 6]))

    f, bus, clk = make()
    bus.replies = [delayed(G2000, 2.0, clk)]
    f.connect()
    s = f.read_state()
    r = f.arm(user_present=True)
    results.append(record("FR4-05 late reply", "FR4-05", [f"reply took 2.0 s > budget {f.read_budget_s}: late={s.late}, t={s.t}, clock now {clk()}", f"arm -> {r.reason}"], f, bus,
                          "late reply keeps the request time, is never fresh and cannot seed; buffer flushed", s.late and not r.accepted and bus.flushes >= 3))

    stale = good_frame((1234,) * 6)
    f, bus, clk = make([G2000], pending=[stale])
    f.connect()
    s = f.read_state()
    results.append(record("FR4-05 residual frame after reconnect", "FR4-05", [f"pending residual frame flushed on connect; first read -> {s.values()}"], f, bus,
                          "residual bytes are never attributed to a new request", s.values() == [2000] * 6))

    # ------------------------------------------------------------------ FR4-06
    f, bus, clk = armed(max_consecutive_rejections=3)
    steps = []
    for target in ("abc", None, ["x"] * 6, [2048] * 5):
        clk.advance(0.01)
        r = f.command(target)
        steps.append(f"command {target!r} -> {r.rejected_reason}; rejections {f._consecutive_rejections}; state {f.state}")
    results.append(record("FR4-06 malformed targets", "FR4-06", steps, f, bus, "no exception, structured rejections counted, stop after the threshold, reference untouched",
                          f.state == "stopped" and bus.written == [] and f.guard.last_sent is None))

    # ------------------------------------------------------------------ FR6-01 in-flight boundaries
    f, bus, clk = armed()
    clk.advance(0.01)
    seq0 = f.validator.frames_seen

    def crossing():
        clk.advance(0.01)
        f.stop("stop during in-flight read")
        f.clear_stop(user_present=True)
        clk.advance(0.01)

    bus.hooks = {("request_positions", "after"): crossing}
    bus.replies = [good_frame((1234,) * 6)]
    s = f.read_state()
    r = f.arm(user_present=True)
    results.append(record("FR6-01 stop+clear during an outstanding read", "FR6-01", [f"read returned {s}; frames_seen {seq0}->{f.validator.frames_seen}", f"arm -> {r.reason}"], f, bus,
                          "the pre-boundary reply (1234) never enters the cache; arm needs a new read", s is None and f.validator.frames_seen == seq0 and not r.accepted and bus.written == []))

    f, bus, clk = armed()
    clk.advance(0.01)
    s0 = f.session

    def reconnect():
        clk.advance(0.01)
        f.disconnect(disable_torque=False)                       # deferred until the read returns; connect() inside is refused
        clk.advance(0.01)

    bus.hooks = {("request_positions", "after"): reconnect}
    bus.replies = [good_frame((1234,) * 6)]
    s = f.read_state()
    f.connect()
    r = f.arm(user_present=True)
    results.append(record("FR6-01 disconnect+reconnect during an outstanding read", "FR6-01", [f"session {s0} -> {f.session}; read returned {s}", f"arm -> {r.reason}"], f, bus,
                          "the old request's reply is discarded; new session has no read", s is None and f.validator.frames_seen == 0 and not r.accepted))

    f, bus, clk = make([G2000])
    f.connect()
    f.read_state()
    clk.advance(0.01)
    bus.hooks = {("set_torque", "after"): lambda: f.stop("stop while the enable returns")}
    r = f.arm(user_present=True)
    clk.advance(0.01)
    results.append(record("FR6-01 enable completes after a stop", "FR6-01", [f"arm -> {r.reason}; state {f.state}; torque {f.torque}", f"command -> {f.command([2050] * 6).rejected_reason}"], f, bus,
                          "never armed; torque honestly known_on; no write", not r.accepted and f.state == "stopped" and f.torque == "known_on" and bus.written == []))

    f, bus, clk = armed()
    clk.advance(0.01)
    bus.hooks = {("write_positions", "after"): lambda: f.stop("stop while the write returns")}
    r = f.command([2050] * 6)
    results.append(record("FR6-01 write completes after a stop", "FR6-01", [f"command -> {r.rejected_reason}; bytes written {bus.written}; confirmed {f.writes}; unconfirmed {f.writes_unconfirmed}"], f, bus,
                          "structured cancelled_after_write with bytes_sent; not committed; stays stopped", r.sent is None and f.writes == 0 and f.writes_unconfirmed == 1 and f.state == "stopped" and not f.guard.seeded))

    # ------------------------------------------------------------------ FR6-02 flush contract
    try:
        GuardedFollower(FakeFrameBus(has_flush=False), JOINT_NAMES, [JointLimits(n) for n in JOINT_NAMES])
        refused = False
    except ValueError:
        refused = True
    stale = good_frame((1234,) * 6)
    f, bus, clk = make([G2000], pending=[stale])
    f.connect()
    bus.pending.append(stale)
    bus.fail = {"flush": OSError("rx overrun")}
    clk.advance(0.01)
    s = f.read_state()
    r = f.arm(user_present=True)
    results.append(record("FR6-02 flush raises before the request (residual frame present)", "FR6-02", [f"bus without flush refused at construction: {refused}", f"read -> {s}; fault {f.fault_reason}", f"arm -> {r.reason}"], f, bus,
                          "no request issued, fault, nothing seeded; a flush-less bus is refused unless it declares isolation", refused and s is None and f.state == "fault" and ("request_positions",) not in bus.calls and bus.written == []))

    # ------------------------------------------------------------------ FR6-03 cleanup retry
    f, bus, clk = make(fail={"enter_bridge": (OSError("bridge"), "after"), "close": OSError("close")})
    f.connect()
    st1, pend1 = f.state, dict(f.cleanup_pending)
    try:
        f.connect()
        reconnect_refused = False
    except RuntimeError:
        reconnect_refused = True
    done = f.disconnect()
    results.append(record("FR6-03 partial connect, close fails, retry", "FR6-03", [f"after connect: state {st1}, pending {pend1}, port open {bus.is_open}", f"connect() refused while pending: {reconnect_refused}", f"second disconnect -> complete={done}, state {f.state}, port open {bus.is_open}"], f, bus,
                          "half-open connection is cleanup_pending, not 'disconnected'; the retry closes it", st1 == "cleanup_pending" and reconnect_refused and done and not bus.is_open))

    f, bus, clk = armed()
    bus.fail = {"set_torque": OSError("t"), "exit_bridge": OSError("b"), "close": OSError("c")}
    d1 = f.disconnect()
    st1, pend1, tq1 = f.state, dict(f.cleanup_pending), f.torque
    retries = []
    done = False
    for _ in range(5):
        done = f.disconnect()
        retries.append((done, dict(f.cleanup_pending), f.torque, bus.torque, bus.bridge, bus.is_open))
        if done:
            break
    results.append(record("FR6-03 combined teardown failures, retry", "FR6-03/FR8-02", [f"first disconnect -> complete={d1}, state {st1}, pending {pend1}, torque {tq1}, device torque {bus.torque}", f"retries (complete, pending, torque, device, bridge, open): {retries}"], f, bus,
                          "all three steps pending after the first call; strict chain torque-off -> exit-bridge -> close, each one-shot fault consumed on its own retry; complete after the chain", not d1 and st1 == "cleanup_pending" and done and f.torque == "known_off" and not bus.is_open and len(retries) == 3))

    # ------------------------------------------------------------------ FR6-04 overflow targets
    f, bus, clk = armed(max_consecutive_rejections=3)
    steps = []
    for _ in range(3):
        clk.advance(0.01)
        r = f.command([10 ** 400] * 6)
        steps.append(f"command [10**400]*6 -> {r.rejected_reason}; rejections {f._consecutive_rejections}; state {f.state}")
    results.append(record("FR6-04 overflowing integer targets", "FR6-04", steps, f, bus, "structured target_not_convertible, counted, stop at the threshold, no write",
                          f.state == "stopped" and bus.written == [] and f._consecutive_rejections == 3))

    # ------------------------------------------------------------------ FR8-01 isolation survives old I/O errors (strict channel)
    f, bus, clk = armed()
    bus.strict = True
    inner = {}

    def incomplete_disconnect():
        bus.fail.update({"set_torque": OSError("t"), "exit_bridge": OSError("b"), "close": OSError("c")})
        inner["result"] = f.disconnect()
        bus.fail["flush"] = OSError("flush after discard")

    bus.hooks = {("request_positions", "after"): incomplete_disconnect}
    bus.replies = [good_frame((1234,) * 6)]
    clk.advance(0.01)
    s = f.read_state()
    cs = f.clear_stop(user_present=True)
    a = f.arm(user_present=True)
    c = f.command([2050] * 6)
    results.append(record("FR8-01 failed cleanup inside a read, then discard-flush fault", "FR8-01",
                          [f"inner disconnect -> {inner['result']}; read -> {s}; state {f.state}; pending {f.cleanup_pending}", f"clear_stop -> {cs}; arm -> {a.reason}; command -> {c.rejected_reason}"], f, bus,
                          "cleanup_pending survives the old read's flush error; clear_stop refused; nothing written", f.state == "cleanup_pending" and cs is False and bus.written == []))

    f, bus, clk = armed(strict=True)
    bus.hooks = {("request_positions", "after"): lambda: f.disconnect()}
    bus.replies = [good_frame((1234,) * 6)]
    clk.advance(0.01)
    s = f.read_state()
    cs = f.clear_stop(user_present=True)
    results.append(record("FR8-01 successful disconnect inside a read, no flush on the closed port", "FR8-01", [f"read -> {s}; state {f.state}; clear_stop -> {cs}"], f, bus,
                          "stays disconnected; the discard flush is skipped on the closed channel", f.state == "disconnected" and cs is False and not any(str(x[0]).endswith("refused_closed_or_no_bridge") for x in bus.calls)))

    # ------------------------------------------------------------------ FR8-02 dependent step fails on a strict channel
    for method in ("set_torque", "exit_bridge"):
        f, bus, clk = armed(strict=True)
        bus.fail = {method: OSError("x")}
        d1 = f.disconnect()
        st1, pend1, open1 = f.state, dict(f.cleanup_pending), bus.is_open
        d2 = f.disconnect()
        results.append(record(f"FR8-02 {method} fails on a strict channel, close deferred, retry", "FR8-02",
                              [f"first disconnect -> {d1}, state {st1}, pending {pend1}, port open {open1}", f"second disconnect -> {d2}, state {f.state}, torque {f.torque}, device {bus.torque}, open {bus.is_open}"], f, bus,
                              "the channel stays open until torque-off / exit-bridge succeed; the retry completes without talking to a closed port",
                              not d1 and open1 and d2 and f.state == "disconnected" and not bus.is_open and not any(str(x[0]).endswith("refused_closed_or_no_bridge") for x in bus.calls)))
    f, bus, clk = armed(strict=True)
    bus.fail = {"set_torque": OSError("t")}
    f.disconnect()
    bus.fail = {"set_torque": OSError("t")}
    d = f.disconnect(force_close=True)
    st = f.state
    try:
        f.connect()
        refused = False
    except RuntimeError:
        refused = True
    f.acknowledge_manual_recovery(user_present=True)
    f.connect()
    results.append(record("FR8-02 persistent torque-off failure -> force_close -> manual_recovery", "FR8-02", [f"force_close -> {d}, state {st}, note {f.events[-3].detail[:80] if len(f.events) > 3 else ''}", f"connect refused while manual_recovery: {refused}; after acknowledge: {f.state}"], f, bus,
                          "forced close enters an explicit manual-recovery isolation; connect only after the operator acknowledges", st == "manual_recovery" and refused and f.state == "connected"))

    # ------------------------------------------------------------------ FR8-03 disconnect while an enable is outstanding
    for strict in (False, True):
        for when in ("before", "after"):
            f, bus, clk = make([G2000], strict=strict)
            f.connect()
            f.read_state()
            clk.advance(0.01)
            inner = {}
            bus.hooks = {("set_torque", when): lambda: inner.update(result=f.disconnect(), state=f.state)}
            r = f.arm(user_present=True)
            n = len(bus.calls)
            again = f.disconnect()
            results.append(record(f"FR8-03 disconnect inside enable ({when}-effect, strict={strict})", "FR8-03",
                                  [f"inner disconnect -> {inner['result']} (state {inner['state']})", f"arm -> {r.reason}; final state {f.state}; torque {f.torque}; device {bus.torque}", f"second disconnect -> {again}, extra calls {bus.calls[n:]}"], f, bus,
                                  "inner disconnect is deferred (pending), cleanup runs after the enable returned: device OFF, no armed, idempotent retry",
                                  inner["result"] is False and not r.accepted and f.state == "disconnected" and bus.torque is False and again and bus.calls[n:] == []))

    # ------------------------------------------------------------------ FR8-04 cancel during connect
    for hook in (("open", "after"), ("enter_bridge", "after"), ("flush", "after")):
        f, bus, clk = make([G2000], strict=True)
        inner = {}
        bus.hooks = {hook: lambda: inner.update(result=f.disconnect(), state=f.state)}
        f.connect()
        st = f.state
        f.connect()
        results.append(record(f"FR8-04 disconnect during connect ({hook[0]} {hook[1]})", "FR8-04", [f"inner disconnect -> {inner['result']} (state {inner['state']}); connect ended {st}; port open {bus.is_open if st != 'connected' else 'n/a'}", f"reconnect -> {f.state}"], f, bus,
                              "a cancelled connect never ends 'connected'; resources released; a later connect works", inner["result"] is False and st == "disconnected" and f.state == "connected"))

    # ------------------------------------------------------------------ FR10-01 stale known_off across a reconnect
    for when in ("before", "after"):
        for raises in (False, True):
            f, bus, clk = make([G2000, G2000], strict=True)
            f.connect()
            f.read_state()
            clk.advance(0.01)
            f.arm(user_present=True)
            f.disconnect()
            tq_before = f.torque
            f.connect()
            clk.advance(0.01)
            f.read_state()
            clk.advance(0.01)
            inner = {}

            def hook():
                inner["result"] = f.disconnect()
                inner["torque_at_request"] = f.torque
                if raises:
                    raise OSError("enable raised after the disconnect request")

            bus.hooks = {("set_torque", when): hook}
            r = f.arm(user_present=True)
            n = len(bus.calls)
            again = f.disconnect()
            results.append(record(f"FR10-01 reconnect after known_off, enable {when}-effect disconnect, raises={raises}", "FR10-01",
                                  [f"torque before reconnect {tq_before}; at the disconnect request inside the enable: {inner['torque_at_request']} (old confirmation withdrawn)", f"arm -> {r.reason}; final torque {f.torque}; device {bus.torque}; state {f.state}; pending {f.cleanup_pending}", f"second disconnect -> {again}, extra calls {bus.calls[n:]}"], f, bus,
                                  "the deferred cleanup sends torque-off although the previous session confirmed off; the device ends OFF; the enable's exception does not override the later off confirmation",
                                  not r.accepted and f.torque == "known_off" and bus.torque is False and f.state == "disconnected" and again and bus.calls[n:] == []))

    ok = all(r["ok"] for r in results)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "hardware_connected": False, "all_ok": ok, "n_scenarios": len(results),
                               "scope": "FakeFrameBus fault injection through GuardedFollower public entry points; no serial port, no torque, no motion",
                               "scenarios": results}, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"all_ok": ok, "n_scenarios": len(results), "failed": [r["scenario"] for r in results if not r["ok"]], "out": str(OUT)}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
