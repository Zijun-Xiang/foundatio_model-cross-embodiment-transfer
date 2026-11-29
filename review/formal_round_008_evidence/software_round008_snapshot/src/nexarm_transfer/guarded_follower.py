"""GuardedFollower: the M2 control chain parser -> StateValidator -> CommandGuard -> bus, offline-testable.
Round 6 (FR4-01/02/03/05/06) + round 8 (FR6-01/02/03/04).

This wrapper never imports pyserial. It talks to a duck-typed transport (`FrameBus`) that returns
RAW reply bytes so the strict parser validates command code, payload length and full checksum on
every read. A FakeFrameBus in tests replays scripted frames, timeouts, corrupted/short-checksum
replies, injected I/O exceptions and lifecycle calls made while a transport call is outstanding.

Contracts
  * Owned clock (FR4-05): the wrapper reads its own monotonic clock for every read and command.
    Callers cannot pass samples or timestamps into the control path; arm()/command() act on the
    LATEST read of THIS wrapper in the CURRENT session only (FR4-03). The consumed-time boundary
    never moves backwards; a non-monotonic clock is a fault.
  * Request epoch (FR6-01): every boundary (connect, stop, clear_stop, fault, disconnect) advances
    `epoch`. read/arm/command capture the epoch (and session) when they START a transport call and
    re-check it when the call RETURNS. A reply that completes after a boundary is discarded (never
    enters the validator or the latest sample); an enable that completes after a boundary never
    yields `armed`; a write that completes after a boundary is reported as cancelled_after_write
    with bytes_sent and is never committed. Entry points are single-owner: a re-entrant
    read/arm/command while a transport call is outstanding is refused.
  * Transport attribution contract (FR6-02): `transport_contract="flush_before_request"` (default)
    REQUIRES a callable bus.flush() that discards already-received input; it is called on connect,
    before every request and after a timeout/late reply. A flush that raises is a fault: the read is
    never attempted / never seedable and recovery (clear_stop + fresh read + arm) is required.
    `transport_contract="isolated_request_response"` is accepted only when the bus ITSELF declares
    `attribution_guarantee == "isolated_request_response"` (the adapter guarantees that a reply can
    only belong to the request just issued); the wrapper records that it relies on this guarantee.
    A bus without flush and without that declaration is refused at construction. read_budget_s must
    be a finite positive number; a reply later than the budget is late (never fresh, never a seed).
  * Write transaction (FR4-01): command() asks the guard for a CANDIDATE, hands it to the bus, and
    COMMITS the reference only after write_positions() returned inside the same epoch. Any write
    exception latches a fault: the guard is invalidated, the physical state is reported unknown.
  * Lifecycle faults + cleanup (FR4-02 / FR6-03): any I/O exception first withdraws the software
    permission to send, invalidates seed/caches/session, then runs the resource cleanup (torque off,
    exit bridge, close). Resources are tracked (open/bridge: closed|open|unknown); a cleanup step
    that fails stays PENDING and the wrapper enters `cleanup_pending`: no connect/read/arm/command
    until a further disconnect() retries the pending steps and confirms completion. Torque is
    known_off / known_on / unknown and only changes on a CONFIRMED bus operation.
  * Recovery boundary (FR4-03): arm() requires a healthy full-integrity read taken AFTER the latest
    boundary; command() requires the latest read to be healthy. Foreign/old samples are rejected.
  * Malformed targets (FR4-06 / FR6-04) are structured rejections (never exceptions) and count toward
    the stop threshold.

The physical stop policy (hold position vs torque off, gravity handling) is NOT decided here (R03).
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .command_guard import CommandGuard, GuardResult, JointLimits, SeedResult, parse_target
from .protocol import FrameError, parse_position_reply
from .state_validity import StateSample, StateValidator

STATES = ("disconnected", "connected", "armed", "stopped", "fault", "cleanup_pending")
TORQUE_STATES = ("known_off", "known_on", "unknown")
TRANSPORT_CONTRACTS = ("flush_before_request", "isolated_request_response")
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
    # flush(): discards already-received input (required under transport_contract="flush_before_request")
    # attribution_guarantee: "isolated_request_response" (required under that contract)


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
    transport_contract: str = "flush_before_request"
    state: str = field(default="disconnected", init=False)
    torque: str = field(default="unknown", init=False)
    events: list[FollowerEvent] = field(default_factory=list, init=False)
    writes: int = field(default=0, init=False)
    writes_unconfirmed: int = field(default=0, init=False)
    epoch: int = field(default=0, init=False)
    cleanup_pending: dict = field(default_factory=dict, init=False)
    cleanup_attempts: int = field(default=0, init=False)
    _consecutive_rejections: int = field(default=0, init=False)
    _latest: StateSample | None = field(default=None, init=False)
    _boundary_seq: int = field(default=0, init=False)
    _last_consumed_t: float | None = field(default=None, init=False)
    _fault_reason: str | None = field(default=None, init=False)
    _io_depth: int = field(default=0, init=False)
    _torque_ops: int = field(default=0, init=False)
    _res: dict = field(default_factory=lambda: {"open": "closed", "bridge": "off"}, init=False)
    _cleanup_wants_torque_off: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if len(self.joint_names) != len(self.limits):
            raise ValueError("joint_names and limits must have the same length")
        if not isinstance(self.max_consecutive_rejections, int) or isinstance(self.max_consecutive_rejections, bool) or self.max_consecutive_rejections <= 0:
            raise ValueError("max_consecutive_rejections must be a positive integer")
        if not isinstance(self.read_budget_s, (int, float)) or isinstance(self.read_budget_s, bool) or not math.isfinite(self.read_budget_s) or not self.read_budget_s > 0:
            raise ValueError("read_budget_s must be a finite positive number")
        if self.transport_contract not in TRANSPORT_CONTRACTS:
            raise ValueError(f"transport_contract must be one of {TRANSPORT_CONTRACTS}")
        if self.transport_contract == "flush_before_request":
            if not callable(getattr(self.bus, "flush", None)):
                raise ValueError("transport has no callable flush(): the 'flush_before_request' contract cannot be honoured (an adapter that isolates request/response itself must declare attribution_guarantee='isolated_request_response' and be used with that contract)")
        else:
            if getattr(self.bus, "attribution_guarantee", None) != "isolated_request_response":
                raise ValueError("transport_contract 'isolated_request_response' requires the bus to declare attribution_guarantee='isolated_request_response'")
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

    def _boundary(self) -> None:
        self.epoch += 1
        self.guard.invalidate()
        self._boundary_seq = self.validator.frames_seen

    def _fault(self, reason: str) -> None:
        """Withdraw the permission to send FIRST, then invalidate everything software-side. Physical state unknown."""
        self.state = "fault"
        self._fault_reason = reason
        self._boundary()
        self._log("fault", reason + "; physical state unknown; fresh read + re-arm required after clear_stop")

    def _flush_bus(self, why: str) -> bool:
        """Input attribution step. True = done (or guaranteed by the adapter); False = the flush RAISED (caller must fault)."""
        if self.transport_contract == "isolated_request_response":
            return True
        try:
            self._io_depth += 1
            try:
                self.bus.flush()
            finally:
                self._io_depth -= 1
            self._log("flush", why)
            return True
        except Exception as e:  # noqa: BLE001
            self._log("flush_failed", f"{why}: {type(e).__name__}")
            return False

    def _call(self, fn: Callable[[], Any]) -> Any:
        """Run one transport call with the re-entrancy depth raised."""
        self._io_depth += 1
        try:
            return fn()
        finally:
            self._io_depth -= 1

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

    @property
    def resources(self) -> dict:
        return dict(self._res)

    # ------------------------------------------------------------------ cleanup (FR6-03)
    def _cleanup(self, disable_torque: bool) -> bool:
        """Attempt every pending resource step; record failures as pending. Returns True when nothing is pending."""
        self.cleanup_attempts += 1
        self._cleanup_wants_torque_off = self._cleanup_wants_torque_off or disable_torque
        pending: dict[str, str] = {}
        if self._cleanup_wants_torque_off and self.torque != "known_off":
            try:
                self._torque_ops += 1
                self._call(lambda: self.bus.set_torque(False))
                self.torque = "known_off"
                self._log("torque_off", "confirmed (gravity policy pending on site)")
            except Exception as e:  # noqa: BLE001
                self.torque = "unknown"
                pending["torque_off"] = type(e).__name__
        if self._res["bridge"] != "off":
            try:
                self._call(self.bus.exit_bridge)
                self._res["bridge"] = "off"
            except Exception as e:  # noqa: BLE001
                self._res["bridge"] = "unknown"
                pending["exit_bridge"] = type(e).__name__
        if self._res["open"] != "closed":
            try:
                self._call(self.bus.close)
                self._res["open"] = "closed"
            except Exception as e:  # noqa: BLE001
                self._res["open"] = "unknown"
                pending["close"] = type(e).__name__
        self.cleanup_pending = pending
        if pending:
            self._log("cleanup_pending", f"attempt {self.cleanup_attempts}: {pending}; resources={self._res}; torque={self.torque}; call disconnect() again to retry")
        else:
            self._cleanup_wants_torque_off = False
            self._log("cleanup_complete", f"attempt {self.cleanup_attempts}; resources={self._res}; torque={self.torque}")
        return not pending

    # ------------------------------------------------------------------ lifecycle
    def connect(self) -> int:
        """Open the transport and enter bridge mode. Torque is NOT touched (stays as last confirmed / unknown).
        Any I/O failure -> fault, cleanup of whatever was opened; the wrapper ends 'disconnected' (retry with connect())
        only when the cleanup is CONFIRMED complete, otherwise 'cleanup_pending'."""
        if self.state == "cleanup_pending":
            raise RuntimeError(f"connect() while cleanup is pending {self.cleanup_pending}: call disconnect() again first")
        if self.state != "disconnected":
            raise RuntimeError(f"connect() in state {self.state}")
        self._latest = None
        self._consecutive_rejections = 0
        self._fault_reason = None
        gen = self.validator.reset()
        self._boundary()
        self._boundary_seq = 0
        try:
            self._res["open"] = "unknown"
            self._call(self.bus.open)
            self._res["open"] = "open"
            self._res["bridge"] = "unknown"
            self._call(self.bus.enter_bridge)
            self._res["bridge"] = "on"
            if not self._flush_bus("connect"):
                raise OSError("input flush failed on connect")
        except Exception as e:  # noqa: BLE001
            self._fault(f"connect_io_error:{type(e).__name__}")
            complete = self._cleanup(disable_torque=False)
            self.state = "disconnected" if complete else "cleanup_pending"
            self._log("connect_failed", f"{self._fault_reason}; cleanup {'complete: retry with connect()' if complete else 'PENDING ' + str(self.cleanup_pending)}")
            return gen
        self.state = "connected"
        guarantee = "flush before every request" if self.transport_contract == "flush_before_request" else "adapter-declared isolated request/response (not verifiable here)"
        self._log("connect", f"session={self.validator.session}; epoch={self.epoch}; torque={self.torque} (not touched); attribution: {guarantee}")
        return gen

    def disconnect(self, disable_torque: bool = True) -> bool:
        """Withdraw send permission, invalidate everything, then run/retry the resource cleanup. Returns True when the cleanup is
        confirmed complete (state 'disconnected'); False leaves 'cleanup_pending' (call again to retry the pending steps)."""
        if self.state == "disconnected" and not self.cleanup_pending:
            return True
        prior = self.state
        self.state = "fault"            # no command can slip through during teardown
        self._boundary()
        complete = self._cleanup(disable_torque)
        self.validator.reset()
        self.guard.invalidate()
        self._latest = None
        self._boundary_seq = 0
        if complete:
            self.state = "disconnected"
            self._fault_reason = None
            self._log("disconnect", f"from {prior}; caches/seed/session cleared; torque={self.torque}")
        else:
            self.state = "cleanup_pending"
            self._fault_reason = "cleanup_pending:" + ",".join(f"{k}:{v}" for k, v in self.cleanup_pending.items())
            self._log("disconnect_incomplete", f"from {prior}: pending {self.cleanup_pending}; torque={self.torque}; resources={self._res}")
        return complete

    def stop(self, reason: str) -> None:
        """Latch a software stop: no further writes, seed dropped, recovery boundary set. Torque untouched (physical policy pending)."""
        if self.state in ("disconnected", "cleanup_pending"):
            self._log("stop_ignored", f"state {self.state}: {reason}")
            return
        self.state = "stopped"
        self._boundary()
        self._log("stop", reason + f"; epoch={self.epoch}; torque={self.torque}")

    def clear_stop(self, user_present: bool) -> None:
        if self.state not in ("stopped", "fault"):
            return
        if user_present is not True:
            raise PermissionError("clear_stop requires user_present=True")
        self._boundary()
        self._consecutive_rejections = 0
        self._latest = None
        self._fault_reason = None
        self.state = "connected"
        self._log("clear_stop", f"boundary_seq={self._boundary_seq}; epoch={self.epoch}; torque={self.torque}; fresh read + arm required")

    # ------------------------------------------------------------------ reading
    def read_state(self) -> StateSample | None:
        """One CMD 96 round trip through the STRICT parser and the validator, timed against read_budget_s and bound to the
        epoch/session in which it was issued. Returns None when nothing may enter the cache (fault, discarded reply, re-entry)."""
        if self.state in ("disconnected", "cleanup_pending"):
            raise RuntimeError(f"read_state() in state {self.state}")
        if self._io_depth > 0:
            self._log("reentrant_read_refused", "a transport call is outstanding")
            return None
        if not self._flush_bus("before request"):
            self._fault("input_flush_failed_before_request")
            return None
        epoch0, session0 = self.epoch, self.validator.session
        t0 = self._now()
        if t0 is None:
            return None
        try:
            raw = self._call(self.bus.request_positions)
        except Exception as e:  # noqa: BLE001
            self._fault(f"read_io_error:{type(e).__name__}")
            self._flush_bus("after read error")
            return None
        if self.epoch != epoch0 or self.validator.session != session0:
            self._log("stale_reply_discarded", f"request epoch {epoch0}/{session0} completed in epoch {self.epoch}/{self.validator.session}; state={self.state}")
            if not self._flush_bus("after discarded reply") and self.state not in ("fault",):
                self._fault("input_flush_failed_after_discarded_reply")
            return None
        t1 = self._now()
        if t1 is None:
            return None
        late_reason = None
        if (t1 - t0) > self.read_budget_s:
            late_reason = f"read_took_{t1 - t0:.3f}s>{self.read_budget_s}s"
            if not self._flush_bus("after late read"):
                self._fault("input_flush_failed_after_late_read")
                return None
        decoded, err = (None, "timeout") if raw is None else parse_position_reply(raw)
        if err is not None:
            self._log("frame_error", str(err.value if isinstance(err, FrameError) else err))
            if raw is None and not self._flush_bus("after timeout"):
                self._fault("input_flush_failed_after_timeout")
                return None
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
        """Enable torque and seed from the latest healthy read taken after the current boundary. Needs user_present=True.
        The enable is bound to the epoch it started in: a boundary during the call never yields 'armed'."""
        if self.state != "connected":
            return SeedResult(False, f"arm_in_state_{self.state}", None)
        if self._io_depth > 0:
            self._log("reentrant_arm_refused", "a transport call is outstanding")
            return SeedResult(False, "reentrant_call_refused", None)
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
        epoch0, ops0 = self.epoch, self._torque_ops
        try:
            self._torque_ops += 1
            self._call(lambda: self.bus.set_torque(True))
        except Exception as e:  # noqa: BLE001
            self.torque = "unknown"                       # the enable may or may not have reached the servos
            self._fault(f"enable_torque_io_error:{type(e).__name__}")   # invalidates the seed just taken
            return SeedResult(False, self._fault_reason, None)
        if self.epoch != epoch0 or self.state != "connected":
            # the enable was delivered, but a stop/fault/disconnect happened while the call was outstanding
            self.torque = "known_on" if self._torque_ops == ops0 + 1 else "unknown"
            self.guard.invalidate()
            self._log("enable_completed_after_boundary", f"enable issued in epoch {epoch0} returned in epoch {self.epoch}; state stays {self.state}; torque={self.torque}")
            return SeedResult(False, f"boundary_during_enable:state={self.state};torque={self.torque}", None)
        self.torque = "known_on"
        self.state = "armed"
        self._consecutive_rejections = 0
        self._log("armed", f"seed={res.seed} session={res.session} seq={sample.seq} epoch={self.epoch}")
        return res

    def command(self, target: Any) -> GuardResult:
        """Write a guarded target computed from the LATEST read. Candidate -> bus write -> commit (same epoch only)."""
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
        if self._io_depth > 0:
            self._log("reentrant_command_refused", "a transport call is outstanding")
            return GuardResult(None, req, none, none, "reentrant_call_refused", self.guard.limits_measured, self.guard.seeded)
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
        epoch0 = self.epoch
        try:
            self._call(lambda: self.bus.write_positions(list(cand.sent)))  # type: ignore[arg-type]
        except Exception as e:  # noqa: BLE001
            self._fault(f"write_io_error:{type(e).__name__}; delivery unknown; reference dropped")
            return GuardResult(None, req, cand.clamped, cand.rate_limited, self._fault_reason, self.guard.limits_measured, False)
        if self.epoch != epoch0 or self.state != "armed":
            # the bytes left in epoch0 but a stop/fault/disconnect happened before the call returned: never commit, never re-arm
            self.writes_unconfirmed += 1
            self.guard.invalidate()
            self._log("write_completed_after_boundary", f"candidate {cand.sent} sent in epoch {epoch0}, returned in epoch {self.epoch}; state stays {self.state}; position may have moved")
            return GuardResult(None, req, cand.clamped, cand.rate_limited, f"cancelled_after_write:bytes_sent;state={self.state};epoch={epoch0}->{self.epoch}", self.guard.limits_measured, False)
        committed = self.guard.commit(cand)
        self.writes += 1
        self._consecutive_rejections = 0
        return committed
