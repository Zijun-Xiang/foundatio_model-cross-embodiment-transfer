"""Round 6 evidence: FR4-01..06 fault injection through the REAL GuardedFollower call chain, logged (no serial port).

Each scenario drives the wrapper's public entry points only (connect / read_state / arm / command / stop /
clear_stop / disconnect) against FakeFrameBus with a fault injected BEFORE or AFTER the transport acted, and
records: the wrapper's event log, every transport call, the physical torque state the fake device holds, the
wrapper's state / torque accounting / guard reference, and the assertion the scenario is meant to prove.

Out: outputs/m2/fault_injection_round6.json  (exit 1 if any scenario's expectation fails)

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
from nexarm_transfer.contracts import JOINT_NAMES  # noqa: E402
from nexarm_transfer.fake_bus import FakeClock, FakeFrameBus, delayed, good_frame  # noqa: E402
from nexarm_transfer.guarded_follower import GuardedFollower  # noqa: E402

OUT = ROOT / "outputs" / "m2" / "fault_injection_round6.json"
G2000 = good_frame((2000,) * 6)


def make(replies=(), *, pending=(), fail=None, clock=None, **kw):
    clk = clock or FakeClock(100.0)
    bus = FakeFrameBus(replies, pending=pending, fail=fail)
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
            f.disconnect()
            steps = [f"armed; disconnect with {method} raising {when} -> state {f.state}, torque {f.torque}, physical {bus.torque}, fault {f.fault_reason}"]
            clk.advance(0.01)
            steps.append(f"command -> {f.command([2050] * 6).rejected_reason}")
            ok = f.state == "disconnected" and not f.guard.seeded and f.validator.frames_seen == 0 and bus.written == []
            ok = ok and (f.torque == "unknown" if method == "set_torque" else f.torque == "known_off")
            results.append(record(f"FR4-02 disconnect {method} raises {when}", "FR4-02", steps, f, bus,
                                  "everything invalidated regardless of where teardown failed; torque unknown when the disable was not confirmed", ok))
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

    ok = all(r["ok"] for r in results)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "hardware_connected": False, "all_ok": ok, "n_scenarios": len(results),
                               "scope": "FakeFrameBus fault injection through GuardedFollower public entry points; no serial port, no torque, no motion",
                               "scenarios": results}, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"all_ok": ok, "n_scenarios": len(results), "failed": [r["scenario"] for r in results if not r["ok"]], "out": str(OUT)}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
