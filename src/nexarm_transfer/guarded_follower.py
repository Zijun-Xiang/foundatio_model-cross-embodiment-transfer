"""GuardedFollower: the M2 control chain parser -> StateValidator -> CommandGuard -> bus, offline-testable.
Round 6 (FR4-01/02/03/05/06), round 8 (FR6-01/02/03/04), round 10 (FR8-01/02/03/04).

This wrapper never imports pyserial. It talks to a duck-typed transport (`FrameBus`) that returns
RAW reply bytes so the strict parser validates command code, payload length and full checksum on
every read. A FakeFrameBus in tests replays scripted frames, timeouts, corrupted/short-checksum
replies, injected I/O exceptions and lifecycle calls made while a transport call is outstanding.

States: disconnected, connecting, connected, armed, stopped, fault, cleanup_pending, manual_recovery.
  * live states (connected / armed / stopped / fault) have an open, bridged channel;
  * cleanup_pending / manual_recovery are ISOLATION states: no connect/read/arm/command/clear_stop,
    and no later I/O error or flush can turn them into an ordinary fault (FR8-01);
  * connecting is cancellable (FR8-04).

Contracts
  * Owned clock (FR4-05): the wrapper reads its own monotonic clock for every read and command;
    arm()/command() act on the LATEST read of THIS wrapper in the CURRENT session only (FR4-03).
  * Request epoch (FR6-01): every boundary (connect, stop, clear_stop, fault, disconnect) advances
    `epoch`. read/arm/command capture it when they START a transport call and re-check it when the
    call RETURNS: a stale reply is discarded, a late enable never yields `armed`, a late write is
    reported cancelled_after_write (bytes_sent) and never committed. Entry points are single-owner:
    re-entrant read/arm/command/connect/clear_stop while a transport call is outstanding are refused.
  * Deferred disconnect (FR8-03/04): disconnect() called while a transport call is outstanding (from
    a callback) withdraws permission immediately (state cleanup_pending, boundary advanced) but DEFERS
    the resource cleanup until that call has returned, so an enable/write/open that is still in flight
    cannot change the device after a 'complete' report; it returns False (pending) and the deferred
    cleanup runs as soon as the outstanding call returns. A connect in progress is cancelled the same
    way and can never end 'connected'.
  * Cleanup dependencies (FR6-03/FR8-02): torque-off and exit-bridge need the open, bridged channel,
    so close() is attempted only after they succeeded (or were not required); a failed dependent step
    keeps the channel open for retry (state cleanup_pending, disconnect() again retries). If a
    dependent step cannot be completed, disconnect(force_close=True) closes the channel and enters
    manual_recovery: the torque state is unknown, nothing may connect until
    acknowledge_manual_recovery(user_present=True) is called after the operator checked the device.
  * Transport attribution contract (FR6-02): 'flush_before_request' (default) requires a callable
    bus.flush(); it is called on connect, before every request and after a timeout/late reply; a
    flush that raises is a fault. 'isolated_request_response' is accepted only when the bus declares
    attribution_guarantee == 'isolated_request_response' (recorded, not verifiable offline).
  * Write transaction (FR4-01): candidate -> bus write -> commit inside the same epoch only.
  * Malformed targets (FR4-06 / FR6-04) are structured rejections and count toward the stop threshold.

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

STATES = ("disconnected", "connecting", "connected", "armed", "stopped", "fault", "cleanup_pending", "manual_recovery")
LIVE_STATES = ("connected", "armed", "stopped", "fault")
ISOLATION_STATES = ("cleanup_pending", "manual_recovery")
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
    _outstanding: list = field(default_factory=list, init=False)
    _deferred_disconnect: dict | None = field(default=None, init=False)
    _in_deferred: bool = field(default=False, init=False)
    _torque_ops: int = field(default=0, init=False)
    _res: dict = field(default_factory=lambda: {"open": "closed", "bridge": "off"}, init=False)
    _cleanup_wants_torque_off: bool = field(default=False, init=False)
    _torque_touched: bool = field(default=False, init=False)
    _torque_confirm_seq: int = field(default=0, init=False)
    _manual_note: str | None = field(default=None, init=False)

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

    def _channel_usable(self) -> bool:
        return self._res["open"] == "open" and self._res["bridge"] == "on"

    def _fault(self, reason: str) -> None:
        """Withdraw the permission to send FIRST, then invalidate everything software-side. Physical state unknown.
        Never overrides an isolation state (FR8-01): an old operation's error cannot revive a closed / half-closed session."""
        self.guard.invalidate()
        if self.state not in LIVE_STATES or self.cleanup_pending:
            self._log("io_error_in_isolation", f"{reason}; state {self.state} kept; cleanup_pending={self.cleanup_pending}")
            return
        self.state = "fault"
        self._fault_reason = reason
        self._boundary()
        self._log("fault", reason + "; physical state unknown; fresh read + re-arm required after clear_stop")

    def _flush_bus(self, why: str) -> bool:
        """Input attribution step. True = done (or guaranteed by the adapter); False = the flush RAISED (caller must fault)."""
        if self.transport_contract == "isolated_request_response":
            return True
        try:
            self._call("flush", self.bus.flush)
            self._log("flush", why)
            return True
        except Exception as e:  # noqa: BLE001
            self._log("flush_failed", f"{why}: {type(e).__name__}")
            return False

    def _call(self, kind: str, fn: Callable[[], Any]) -> Any:
        """Run one transport call with the re-entrancy depth raised; a disconnect deferred during the call runs when it returns."""
        self._io_depth += 1
        self._outstanding.append(kind)
        try:
            return fn()
        finally:
            self._io_depth -= 1
            self._outstanding.pop()
            if self._io_depth == 0 and self._deferred_disconnect is not None and not self._in_deferred:
                req = self._deferred_disconnect
                self._deferred_disconnect = None
                self._in_deferred = True
                try:
                    self._log("deferred_disconnect_running", f"outstanding {kind} returned; running the cleanup requested during it")
                    self._finish_disconnect(req["disable_torque"], req["force_close"], req["prior"])
                finally:
                    self._in_deferred = False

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

    @property
    def manual_recovery_note(self) -> str | None:
        return self._manual_note

    # ------------------------------------------------------------------ cleanup (FR6-03 / FR8-02 / FR8-03)
    def _cleanup(self, disable_torque: bool, force_close: bool) -> tuple[bool, bool]:
        """Attempt the pending resource steps in dependency order (torque-off needs the bridged port, exit-bridge needs the port,
        close comes last). A failed dependent step keeps its channel for retry; the bridge is re-entered for a pending torque-off
        (controlled cleanup re-entry, never a motion permission). Returns (complete, manual_recovery_required)."""
        self.cleanup_attempts += 1
        self._cleanup_wants_torque_off = self._cleanup_wants_torque_off or disable_torque
        pending: dict[str, str] = {}
        port_ok = self._res["open"] in ("open", "unknown")
        torque_ok = (not self._cleanup_wants_torque_off) or self.torque == "known_off" or not self._torque_touched
        if not torque_ok:
            if port_ok:
                if self._res["bridge"] != "on":
                    try:
                        self._call("enter_bridge", self.bus.enter_bridge)
                        self._res["bridge"] = "on"
                        self._log("cleanup_reenter_bridge", "bridge re-entered only to deliver the pending torque-off")
                    except Exception as e:  # noqa: BLE001
                        self._res["bridge"] = "unknown"
                        pending["enter_bridge_for_torque_off"] = type(e).__name__
                if self._res["bridge"] == "on":
                    try:
                        self._torque_ops += 1
                        self._call("torque_off", lambda: self.bus.set_torque(False))
                        self.torque = "known_off"
                        self._torque_confirm_seq += 1
                        torque_ok = True
                        self._log("torque_off", "confirmed (gravity policy pending on site)")
                    except Exception as e:  # noqa: BLE001
                        self.torque = "unknown"
                        pending["torque_off"] = type(e).__name__
            else:
                pending["torque_off"] = "port_closed:not_retryable"
        if self._res["bridge"] != "off":
            if port_ok and (torque_ok or force_close):
                try:
                    self._call("exit_bridge", self.bus.exit_bridge)
                    self._res["bridge"] = "off"
                except Exception as e:  # noqa: BLE001
                    self._res["bridge"] = "unknown"
                    pending["exit_bridge"] = type(e).__name__
            elif not port_ok:
                pending["exit_bridge"] = "port_closed:not_retryable"
            else:
                pending["exit_bridge"] = "deferred_until_torque_off_succeeds"
        bridge_ok = self._res["bridge"] == "off"
        manual = False
        if self._res["open"] != "closed":
            if (torque_ok and bridge_ok) or force_close:
                try:
                    self._call("close", self.bus.close)
                    self._res["open"] = "closed"
                    if not (torque_ok and bridge_ok):
                        manual = True
                except Exception as e:  # noqa: BLE001
                    self._res["open"] = "unknown"
                    pending["close"] = type(e).__name__
            else:
                pending["close"] = "deferred_until_torque_off/exit_bridge_succeed (channel kept open for retry; disconnect(force_close=True) to abandon)"
        elif not torque_ok:
            manual = True                                     # port already closed, torque never confirmed off
        self.cleanup_pending = {} if manual else pending
        if manual:
            self._manual_note = f"channel closed with unconfirmed steps {pending or 'torque_off'}; device torque {self.torque}: check / power-cycle the device before acknowledge_manual_recovery(user_present=True)"
            self._log("manual_recovery_required", self._manual_note)
        elif pending:
            self._log("cleanup_pending", f"attempt {self.cleanup_attempts}: {pending}; resources={self._res}; torque={self.torque}; call disconnect() again to retry")
        else:
            self._cleanup_wants_torque_off = False
            self._log("cleanup_complete", f"attempt {self.cleanup_attempts}; resources={self._res}; torque={self.torque}")
        return (not pending and not manual), manual

    def _finish_disconnect(self, disable_torque: bool, force_close: bool, prior: str) -> bool:
        complete, manual = self._cleanup(disable_torque, force_close)
        self.validator.reset()
        self.guard.invalidate()
        self._latest = None
        self._boundary_seq = 0
        if manual:
            self.state = "manual_recovery"
            self._fault_reason = "manual_recovery:" + (self._manual_note or "")
            self._log("disconnect_manual_recovery", f"from {prior}; torque={self.torque}; resources={self._res}")
            return False
        if complete:
            self.state = "disconnected"
            self._fault_reason = None
            self._log("disconnect", f"from {prior}; caches/seed/session cleared; torque={self.torque}")
            return True
        self.state = "cleanup_pending"
        self._fault_reason = "cleanup_pending:" + ",".join(f"{k}:{v}" for k, v in self.cleanup_pending.items())
        self._log("disconnect_incomplete", f"from {prior}: pending {self.cleanup_pending}; torque={self.torque}; resources={self._res}")
        return False

    # ------------------------------------------------------------------ lifecycle
    def connect(self) -> int:
        """Open the transport and enter bridge mode (cancellable: a disconnect() during any step aborts and cleans up).
        Torque is NOT touched. Any I/O failure -> cleanup of whatever was opened; 'disconnected' only when confirmed."""
        if self.state in ISOLATION_STATES:
            raise RuntimeError(f"connect() in state {self.state}: pending {self.cleanup_pending or self._manual_note}")
        if self.state != "disconnected":
            raise RuntimeError(f"connect() in state {self.state}")
        if self._io_depth > 0:
            raise RuntimeError("connect() while a transport call is outstanding")
        self._latest = None
        self._consecutive_rejections = 0
        self._fault_reason = None
        gen = self.validator.reset()
        self._boundary()
        self._boundary_seq = 0
        self.state = "connecting"
        epoch0 = self.epoch

        def cancelled() -> bool:
            return self.epoch != epoch0 or self.state != "connecting"

        try:
            self._res["open"] = "unknown"
            self._call("open", self.bus.open)
            if cancelled():
                self._log("connect_cancelled", f"after open: state {self.state}")
                return gen
            self._res["open"] = "open"
            self._res["bridge"] = "unknown"
            self._call("enter_bridge", self.bus.enter_bridge)
            if cancelled():
                self._log("connect_cancelled", f"after enter_bridge: state {self.state}")
                return gen
            self._res["bridge"] = "on"
            ok = self._flush_bus("connect")
            if cancelled():
                self._log("connect_cancelled", f"after flush: state {self.state}")
                return gen
            if not ok:
                raise OSError("input flush failed on connect")
        except Exception as e:  # noqa: BLE001
            if cancelled():
                self._log("connect_cancelled", f"exception {type(e).__name__} after cancellation: state {self.state}")
                return gen
            reason = f"connect_io_error:{type(e).__name__}"
            self._boundary()
            self._log("connect_failed", reason)
            self._finish_disconnect(disable_torque=False, force_close=False, prior="connecting")
            if self.state == "disconnected":
                self._fault_reason = reason          # keep the connect error visible after a confirmed cleanup
            return gen
        self.state = "connected"
        guarantee = "flush before every request" if self.transport_contract == "flush_before_request" else "adapter-declared isolated request/response (not verifiable here)"
        self._log("connect", f"session={self.validator.session}; epoch={self.epoch}; torque={self.torque} (not touched); attribution: {guarantee}")
        return gen

    def disconnect(self, disable_torque: bool = True, force_close: bool = False) -> bool:
        """Withdraw send permission and invalidate everything NOW; run (or retry) the resource cleanup. Returns True only when the
        cleanup is confirmed complete ('disconnected'). Called while a transport call is outstanding, it defers the cleanup until
        that call returns (state 'cleanup_pending' meanwhile) and returns False."""
        if self.state == "manual_recovery":
            self._log("disconnect_ignored", "manual_recovery: acknowledge_manual_recovery(user_present=True) first")
            return False
        if self.state == "disconnected" and not self.cleanup_pending and self._res["open"] == "closed":
            return True
        prior = self.state
        if self._io_depth > 0 and not self._in_deferred:
            self.state = "cleanup_pending"
            self._boundary()
            self.cleanup_pending = {"outstanding_io": self._outstanding[-1]}
            req = self._deferred_disconnect or {"disable_torque": False, "force_close": False, "prior": prior}
            req["disable_torque"] = req["disable_torque"] or disable_torque
            req["force_close"] = req["force_close"] or force_close
            self._deferred_disconnect = req
            self._log("disconnect_deferred", f"transport call '{self._outstanding[-1]}' outstanding: permission withdrawn now, cleanup runs when it returns")
            return False
        self.state = "cleanup_pending" if prior in ISOLATION_STATES else "fault"
        self._boundary()
        return self._finish_disconnect(disable_torque, force_close, prior)

    def acknowledge_manual_recovery(self, user_present: bool) -> None:
        """Operator confirms the device was checked (torque / position) after a forced close; the wrapper may connect again."""
        if self.state != "manual_recovery":
            return
        if user_present is not True:
            raise PermissionError("acknowledge_manual_recovery requires user_present=True")
        self.cleanup_pending = {}
        self._cleanup_wants_torque_off = False
        self._res = {"open": "closed", "bridge": "off"}
        self.torque = "unknown"
        self._torque_touched = False                      # the operator checked the device: nothing pending to undo
        self.state = "disconnected"
        self._log("manual_recovery_acknowledged", self._manual_note or "")
        self._manual_note = None

    def stop(self, reason: str) -> None:
        """Latch a software stop: no further writes, seed dropped, recovery boundary set. Torque untouched (physical policy pending)."""
        if self.state not in LIVE_STATES:
            self._log("stop_ignored", f"state {self.state}: {reason}")
            return
        self.state = "stopped"
        self._boundary()
        self._log("stop", reason + f"; epoch={self.epoch}; torque={self.torque}")

    def clear_stop(self, user_present: bool) -> bool:
        """Leave stopped/fault. Refused (False) while a transport call is outstanding, while cleanup is pending or when the
        channel is not confirmed open and bridged (FR8-01): those need disconnect() / acknowledge / connect() instead."""
        if self.state not in ("stopped", "fault"):
            return False
        if user_present is not True:
            raise PermissionError("clear_stop requires user_present=True")
        if self._io_depth > 0 or self.cleanup_pending or not self._channel_usable():
            self._log("clear_stop_refused", f"io_outstanding={self._io_depth > 0} cleanup_pending={self.cleanup_pending} resources={self._res}")
            return False
        self._boundary()
        self._consecutive_rejections = 0
        self._latest = None
        self._fault_reason = None
        self.state = "connected"
        self._log("clear_stop", f"boundary_seq={self._boundary_seq}; epoch={self.epoch}; torque={self.torque}; fresh read + arm required")
        return True

    # ------------------------------------------------------------------ reading
    def read_state(self) -> StateSample | None:
        """One CMD 96 round trip through the STRICT parser and the validator, timed against read_budget_s and bound to the
        epoch/session in which it was issued. Returns None when nothing may enter the cache (fault, discarded reply, re-entry)."""
        if self.state not in LIVE_STATES:
            raise RuntimeError(f"read_state() in state {self.state}")
        if self._io_depth > 0:
            self._log("reentrant_read_refused", "a transport call is outstanding")
            return None
        epoch0, session0 = self.epoch, self.validator.session
        if not self._flush_bus("before request"):
            self._fault("input_flush_failed_before_request")
            return None
        if self.epoch != epoch0 or self.state not in LIVE_STATES:
            self._log("read_abandoned", f"boundary during the pre-request flush: state {self.state}")
            return None
        t0 = self._now()
        if t0 is None:
            return None
        try:
            raw = self._call("read", self.bus.request_positions)
        except Exception as e:  # noqa: BLE001
            if self.epoch == epoch0 and self.state in LIVE_STATES:
                self._fault(f"read_io_error:{type(e).__name__}")
                self._flush_bus("after read error")
            else:
                self._log("io_error_in_isolation", f"read_io_error:{type(e).__name__} after a boundary; state {self.state} kept")
            return None
        if self.epoch != epoch0 or self.validator.session != session0 or self.state not in LIVE_STATES:
            self._log("stale_reply_discarded", f"request epoch {epoch0}/{session0} completed in epoch {self.epoch}/{self.validator.session}; state={self.state}")
            if self._channel_usable() and self.state in LIVE_STATES:
                if not self._flush_bus("after discarded reply"):
                    self._fault("input_flush_failed_after_discarded_reply")
            else:
                self._log("flush_skipped", "channel not usable after the boundary")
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
            if self.epoch != epoch0 or self.state not in LIVE_STATES:
                self._log("stale_reply_discarded", "boundary during the post-late flush")
                return None
        decoded, err = (None, "timeout") if raw is None else parse_position_reply(raw)
        if err is not None:
            self._log("frame_error", str(err.value if isinstance(err, FrameError) else err))
            if raw is None:
                if not self._flush_bus("after timeout"):
                    self._fault("input_flush_failed_after_timeout")
                    return None
                if self.epoch != epoch0 or self.state not in LIVE_STATES:
                    self._log("stale_reply_discarded", "boundary during the post-timeout flush")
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
        if self.cleanup_pending or not self._channel_usable():
            return SeedResult(False, f"channel_not_usable:{self._res}", None)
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
        epoch0 = self.epoch
        # FR10-01: the enable is ABOUT to change the torque, so the old confirmation (e.g. known_off from the previous disconnect)
        # is withdrawn before the I/O starts; any cleanup that runs during the call therefore sees a pending, not a confirmed, state
        self.torque = "unknown"
        self._torque_touched = True
        confirm0 = self._torque_confirm_seq

        def enable():
            self._torque_ops += 1
            self.bus.set_torque(True)
            self.torque = "known_on"                       # the enable returned: delivered (a deferred cleanup may turn it off right after)
            self._torque_confirm_seq += 1

        try:
            self._call("enable", enable)
        except Exception as e:  # noqa: BLE001
            if self._torque_confirm_seq == confirm0:
                self.torque = "unknown"                   # no later confirmation happened: the enable may or may not have reached the servos
            else:
                self._log("torque_confirmation_kept", f"enable raised {type(e).__name__} but a later torque confirmation ({self.torque}) stands")
            if self.epoch == epoch0 and self.state == "connected":
                self._fault(f"enable_torque_io_error:{type(e).__name__}")
            else:
                self._log("io_error_in_isolation", f"enable_torque_io_error:{type(e).__name__} after a boundary; state {self.state} kept")
                self.guard.invalidate()
            return SeedResult(False, self._fault_reason or f"enable_torque_io_error:{type(e).__name__};state={self.state}", None)
        if self.epoch != epoch0 or self.state != "connected":
            self.guard.invalidate()
            self._log("enable_completed_after_boundary", f"enable issued in epoch {epoch0} returned in epoch {self.epoch}; state stays {self.state}; torque={self.torque}")
            return SeedResult(False, f"boundary_during_enable:state={self.state};torque={self.torque}", None)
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
            self._call("write", lambda: self.bus.write_positions(list(cand.sent)))  # type: ignore[arg-type]
        except Exception as e:  # noqa: BLE001
            if self.epoch == epoch0 and self.state == "armed":
                self._fault(f"write_io_error:{type(e).__name__}; delivery unknown; reference dropped")
                return GuardResult(None, req, cand.clamped, cand.rate_limited, self._fault_reason, self.guard.limits_measured, False)
            self.guard.invalidate()
            self._log("io_error_in_isolation", f"write_io_error:{type(e).__name__} after a boundary; state {self.state} kept")
            return GuardResult(None, req, cand.clamped, cand.rate_limited, f"write_io_error:{type(e).__name__};state={self.state}", self.guard.limits_measured, False)
        if self.epoch != epoch0 or self.state != "armed":
            self.writes_unconfirmed += 1
            self.guard.invalidate()
            self._log("write_completed_after_boundary", f"candidate {cand.sent} sent in epoch {epoch0}, returned in epoch {self.epoch}; state stays {self.state}; position may have moved")
            return GuardResult(None, req, cand.clamped, cand.rate_limited, f"cancelled_after_write:bytes_sent;state={self.state};epoch={epoch0}->{self.epoch}", self.guard.limits_measured, False)
        committed = self.guard.commit(cand)
        self.writes += 1
        self._consecutive_rejections = 0
        return committed
