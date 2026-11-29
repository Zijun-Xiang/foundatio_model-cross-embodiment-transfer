"""GuardedFollower: the M2 control chain parser -> StateValidator -> CommandGuard -> bus, offline-testable.
Round 6 (FR4-01/02/03/05/06).

This wrapper never imports pyserial. It talks to a duck-typed transport (`FrameBus`) that returns
RAW reply bytes so the strict parser validates command code, payload length and full checksum on
every read. A FakeFrameBus in tests replays scripted frames, timeouts, corrupted/short-checksum
replies and injected I/O exceptions.

Contracts
  * Owned clock (FR4-05): the wrapper reads its own monotonic clock for every read and command.
    Callers cannot pass samples or timestamps into the control path; arm()/command() act on the
    LATEST read of THIS wrapper in the CURRENT session only (FR4-03). The consumed-time boundary
    never moves backwards; a non-monotonic clock is a fault.
  * Read request contract: request_positions() is timed; a reply that arrives after read_budget_s is
    a LATE read (never fresh, never a seed); the sample time is the request start time. The
    transport buffer is flushed on connect and after any timeout/late read when the bus offers flush().
  * Write transaction (FR4-01): command() asks the guard for a CANDIDATE, hands it to the bus, and
    COMMITS the reference only after write_positions() returned. Any write exception latches a
    fault: the guard is invalidated (no reference), the physical state is reported unknown, and a
    fresh healthy read + re-arm are required.
  * Lifecycle faults (FR4-02): any I/O exception in connect/arm/disconnect first withdraws the
    software permission to send (state fault), invalidates seed/caches/session, then attempts the
    remaining cleanup in finally blocks. Torque is tracked as known_off / known_on / unknown and only
    changes on a CONFIRMED bus operation; an exception leaves it unknown.
  * Recovery boundary (FR4-03): stop(), clear_stop(), connect() and faults record a boundary; arm()
    requires a healthy full-integrity read taken AFTER the boundary, and command() requires the
    latest read to be healthy. Samples from other wrappers or earlier sessions are rejected by token.
  * Malformed targets (FR4-06) are structured rejections and count toward the stop threshold.

The physical stop policy (hold position vs torque off, gravity handling) is NOT decided here (R03).
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .command_guard import CommandGuard, GuardResult, JointLimits, SeedResult, parse_target
from .protocol import FrameError, parse_position_reply
from .state_validity import StateSample, StateValidator

STATES = ("disconnected", "connected", "armed", "stopped", "fault")
TORQUE_STATES = ("known_off", "known_on", "unknown")
LATCHING_REASON_PREFIXES = ("observation_stale", "observation_not_usable", "consumer_clock", "sample_clock_invalid", "sample_late", "session_mismatch", "sample_older", "no_valid_seed", "no_valid_measurement", "latest_read_unhealthy", "clock_non_monotonic")


class FrameBus(Protocol):
    def open(self) -> None: ...
    def close(self) -> None: ...
    @property
    def is_open(self) -> bool: ...
    def enter_bridge(self) -> None: ...
    def exit_bridge(self) -> None: ...
    def request_positions(self) -> bytes | None: ...
    def write_positions(self, positions: Sequence[int]) -> None: ...
    def set_torque(self, on: bool) -> None: ...
    # optional: flush() clears pending input so a later reply cannot be attributed to a new request


@dataclass
class FollowerEvent:
    t: float
    kind: str
    detail: str


@dataclass
class GuardedFollower:
    bus: Any
    joint_names: Sequence[str]
    limits: Sequence[JointLimits]
    clock: Callable[[], float] = time.monotonic
    validator_kwargs: dict = field(default_factory=dict)
    guard_kwargs: dict = field(default_factory=dict)
    max_consecutive_rejections: int = 3
    read_budget_s: float = 0.1
    flush_before_read: bool = True
    state: str = field(default="disconnected", init=False)
    torque: str = field(default="unknown", init=False)
    events: list[FollowerEvent] = field(default_factory=list, init=False)
    writes: int = field(default=0, init=False)
    _consecutive_rejections: int = field(default=0, init=False)
    _latest: StateSample | None = field(default=None, init=False)
    _boundary_seq: int = field(default=0, init=False)
    _last_consumed_t: float | None = field(default=None, init=False)
    _fault_reason: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if len(self.joint_names) != len(self.limits):
            raise ValueError("joint_names and limits must have the same length")
        if not isinstance(self.max_consecutive_rejections, int) or isinstance(self.max_consecutive_rejections, bool) or self.max_consecutive_rejections <= 0:
            raise ValueError("max_consecutive_rejections must be a positive integer")
        if not isinstance(self.read_budget_s, (int, float)) or isinstance(self.read_budget_s, bool) or not self.read_budget_s > 0:
            raise ValueError("read_budget_s must be a positive number")
        self.validator = StateValidator(self.joint_names, clock=self.clock, **self.validator_kwargs)
        self.guard = CommandGuard(list(self.limits), **self.guard_kwargs)

    # ------------------------------------------------------------------ helpers
    def _log(self, kind: str, detail: str = "") -> None:
        try:
            t = float(self.clock())
        except Exception:  # noqa: BLE001
            t = float("nan")
        self.events.append(FollowerEvent(t, kind, detail))

    def _now(self) -> float | None:
        """Owned monotonic clock with a non-decreasing consumed-time boundary. None -> clock fault (already latched)."""
        try:
            t = float(self.clock())
        except Exception as e:  # noqa: BLE001
            self._fault(f"clock_error:{type(e).__name__}")
            return None
        if t != t or t in (float("inf"), float("-inf")):
            self._fault("clock_non_finite")
            return None
        if self._last_consumed_t is not None and t < self._last_consumed_t:
            self._fault(f"clock_non_monotonic:{t}<{self._last_consumed_t}")
            return None
        self._last_consumed_t = t
        return t

    def _fault(self, reason: str) -> None:
        """Withdraw the permission to send FIRST, then invalidate everything software-side. Physical state unknown."""
        self.state = "fault"
        self._fault_reason = reason
        self.guard.invalidate()
        self._boundary_seq = self.validator.frames_seen
        self._log("fault", reason + "; physical state unknown; fresh read + re-arm required after clear_stop")

    def _flush_bus(self, why: str) -> None:
        fl = getattr(self.bus, "flush", None)
        if callable(fl):
            try:
                fl()
                self._log("flush", why)
            except Exception as e:  # noqa: BLE001
                self._log("flush_failed", f"{why}: {type(e).__name__}")

    @property
    def generation(self) -> int:
        return self.validator.generation

    @property
    def session(self) -> str:
        return self.validator.session

    @property
    def latest_sample(self) -> StateSample | None:
        return self._latest

    @property
    def fault_reason(self) -> str | None:
        return self._fault_reason

    @property
    def torque_on(self) -> bool | None:
        return {"known_on": True, "known_off": False}.get(self.torque)

    # ------------------------------------------------------------------ lifecycle
    def connect(self) -> int:
        """Open the transport and enter bridge mode. Torque is NOT touched (stays as last confirmed / unknown).
        Any I/O failure -> fault (caches invalidated, cleanup attempted)."""
        if self.state != "disconnected":
            raise RuntimeError(f"connect() in state {self.state}")
        self.guard.invalidate()
        self._latest = None
        self._consecutive_rejections = 0
        self._fault_reason = None
        gen = self.validator.reset()
        self._boundary_seq = 0
        try:
            self.bus.open()
            self.bus.enter_bridge()
            self._flush_bus("connect")
        except Exception as e:  # noqa: BLE001
            self._fault(f"connect_io_error:{type(e).__name__}")
            self.torque = "unknown"          # bridge/torque state after a half-open connect is not known
            try:
                self.bus.close()
            except Exception as e2:  # noqa: BLE001
                self._log("connect_cleanup_failed", f"close:{type(e2).__name__}")
            self.state = "disconnected"      # nothing is usable; the caller retries with connect()
            self._log("connect_failed", f"{self._fault_reason}; wrapper back to disconnected; retry with connect()")
            return gen
        self.state = "connected"
        self._log("connect", f"session={self.validator.session}; torque={self.torque} (not touched)")
        return gen

    def disconnect(self, disable_torque: bool = True) -> None:
        """Withdraw send permission, try to disable torque / leave bridge / close, invalidate everything regardless."""
        if self.state == "disconnected":
            return
        prior = self.state
        self.state = "fault"            # no command can slip through during teardown
        self.guard.invalidate()
        problems: list[str] = []
        try:
            if disable_torque and self.torque != "known_off":
                try:
                    self.bus.set_torque(False)
                    self.torque = "known_off"
                    self._log("torque_off", "confirmed on disconnect (gravity policy pending on site)")
                except Exception as e:  # noqa: BLE001
                    self.torque = "unknown"
                    problems.append(f"set_torque_off:{type(e).__name__}")
            try:
                self.bus.exit_bridge()
            except Exception as e:  # noqa: BLE001
                problems.append(f"exit_bridge:{type(e).__name__}")
        finally:
            try:
                self.bus.close()
            except Exception as e:  # noqa: BLE001
                problems.append(f"close:{type(e).__name__}")
            self.validator.reset()
            self.guard.invalidate()
            self._latest = None
            self._boundary_seq = 0
            if problems:
                self.state = "disconnected"
                self._fault_reason = "disconnect_io_error:" + ",".join(problems)
                self._log("disconnect_with_errors", f"from {prior}: {problems}; torque={self.torque}")
            else:
                self.state = "disconnected"
                self._fault_reason = None
                self._log("disconnect", f"from {prior}; caches/seed/session cleared; torque={self.torque}")

    def stop(self, reason: str) -> None:
        """Latch a software stop: no further writes, seed dropped, recovery boundary set. Torque untouched (physical policy pending)."""
        self.state = "stopped"
        self.guard.invalidate()
        self._boundary_seq = self.validator.frames_seen
        self._log("stop", reason + f"; torque={self.torque}")

    def clear_stop(self, user_present: bool) -> None:
        if self.state not in ("stopped", "fault"):
            return
        if user_present is not True:
            raise PermissionError("clear_stop requires user_present=True")
        self.guard.invalidate()
        self._consecutive_rejections = 0
        self._boundary_seq = self.validator.frames_seen    # a NEW healthy read after this point is required to arm
        self._latest = None
        self._fault_reason = None
        self.state = "connected"
        self._log("clear_stop", f"boundary_seq={self._boundary_seq}; torque={self.torque}; fresh read + arm required")

    # ------------------------------------------------------------------ reading
    def read_state(self) -> StateSample | None:
        """One CMD 96 round trip through the STRICT parser and the validator, timed against read_budget_s.
        Returns None only when the wrapper's own clock faulted."""
        if self.state == "disconnected":
            raise RuntimeError("read_state() while disconnected")
        if self.flush_before_read:
            self._flush_bus("before request")
        t0 = self._now()
        if t0 is None:
            return None
        try:
            raw = self.bus.request_positions()
        except Exception as e:  # noqa: BLE001
            self._fault(f"read_io_error:{type(e).__name__}")
            self._flush_bus("after read error")
            return None
        t1 = self._now()
        if t1 is None:
            return None
        late_reason = None
        if (t1 - t0) > self.read_budget_s:
            late_reason = f"read_took_{t1 - t0:.3f}s>{self.read_budget_s}s"
            self._flush_bus("after late read")
        decoded, err = (None, "timeout") if raw is None else parse_position_reply(raw)
        if err is not None:
            self._log("frame_error", str(err.value if isinstance(err, FrameError) else err))
            if raw is None:
                self._flush_bus("after timeout")
        sample = self.validator.update_from_decoded(decoded, now=t0, late_reason=late_reason)
        self._latest = sample
        if late_reason:
            self._log("late_read", late_reason)
        return sample

    # ------------------------------------------------------------------ arming / commanding
    def _latest_bound(self) -> tuple[StateSample | None, str | None]:
        s = self._latest
        if s is None:
            return None, ("no_read_in_session" if self._boundary_seq == 0 else f"no_read_after_boundary:none<={self._boundary_seq}")
        if s.issuer != self.validator.issuer or s.session != self.validator.session:
            return None, "latest_sample_from_other_session"
        if s.seq <= self._boundary_seq:
            return None, f"no_read_after_boundary:{s.seq}<={self._boundary_seq}"
        return s, None

    def arm(self, user_present: bool) -> SeedResult:
        """Enable torque and seed from the latest healthy read taken after the current boundary. Needs user_present=True."""
        if self.state != "connected":
            return SeedResult(False, f"arm_in_state_{self.state}", None)
        if user_present is not True:
            return SeedResult(False, "user_not_present", None)
        sample, why = self._latest_bound()
        if sample is None:
            self._log("arm_rejected", why or "")
            return SeedResult(False, why, None)
        now = self._now()
        if now is None:
            return SeedResult(False, self._fault_reason, None)
        res = self.guard.seed_from_sample(sample, now)
        if not res.accepted:
            self._log("arm_rejected", res.reason or "")
            return res
        try:
            self.bus.set_torque(True)
        except Exception as e:  # noqa: BLE001
            self.torque = "unknown"                       # the enable may or may not have reached the servos
            self._fault(f"enable_torque_io_error:{type(e).__name__}")   # invalidates the seed just taken
            return SeedResult(False, self._fault_reason, None)
        self.torque = "known_on"
        self.state = "armed"
        self._consecutive_rejections = 0
        self._log("armed", f"seed={res.seed} session={res.session} seq={sample.seq}")
        return res

    def command(self, target: Any) -> GuardResult:
        """Write a guarded target computed from the LATEST read. Candidate -> bus write -> commit."""
        n = len(self.limits)
        none = (False,) * n
        vals, pwhy = parse_target(target, n)
        req = vals if vals is not None else ()

        def rej(reason: str, latching: bool | None = None) -> GuardResult:
            self._consecutive_rejections += 1
            self._log("command_rejected", reason)
            if self.state == "armed":
                if latching is True or (latching is None and reason.startswith(LATCHING_REASON_PREFIXES)) or self._consecutive_rejections >= self.max_consecutive_rejections:
                    self.stop(reason)
            return GuardResult(None, req, none, none, reason, self.guard.limits_measured, self.guard.seeded)

        if self.state != "armed":
            self._log("command_rejected", f"command_in_state_{self.state}")
            return GuardResult(None, req, none, none, f"command_in_state_{self.state}", self.guard.limits_measured, self.guard.seeded)
        if pwhy is not None:
            return rej(pwhy, latching=False)
        sample, why = self._latest_bound()
        if sample is None:
            return rej("latest_read_unhealthy:" + (why or ""), latching=True)
        if not sample.motion_ok:
            return rej("latest_read_unhealthy:" + ("late" if sample.late else ("clock" if not sample.clock_ok else ("integrity" if sample.integrity != "full" else "unusable"))), latching=True)
        now = self._now()
        if now is None:
            return GuardResult(None, req, none, none, self._fault_reason or "clock_fault", self.guard.limits_measured, self.guard.seeded)
        cand = self.guard.propose_sample(req, sample, now)
        if cand.rejected_reason is not None:
            return rej(cand.rejected_reason)
        try:
            self.bus.write_positions(list(cand.sent))  # type: ignore[arg-type]
        except Exception as e:  # noqa: BLE001
            self._fault(f"write_io_error:{type(e).__name__}; delivery unknown; reference dropped")
            return GuardResult(None, req, cand.clamped, cand.rate_limited, self._fault_reason, self.guard.limits_measured, False)
        committed = self.guard.commit(cand)
        self.writes += 1
        self._consecutive_rejections = 0
        return committed
