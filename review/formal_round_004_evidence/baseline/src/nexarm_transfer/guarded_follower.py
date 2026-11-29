"""GuardedFollower: the M2 control chain parser -> StateValidator -> CommandGuard -> bus, offline-testable.

This wrapper never imports pyserial. It talks to a small duck-typed transport (`FrameBus`) that
returns RAW reply bytes, so the strict parser (nexarm_transfer.protocol) validates command code,
payload length and full checksum on every read. A FakeFrameBus in tests replays scripted frames,
timeouts, corrupted and short-checksum replies.

Lifecycle (explicit, no implicit motion):
  disconnected --connect()--> connected          torque OFF; validator.reset() and guard.reset() (new generation)
  connected    --arm(sample, now, user_present=True)--> armed   torque ON only here, only with a fresh full-integrity seed
  armed        --command(target, sample, now)--> armed          writes ONLY what the guard accepted
  any          --stop(reason)--> stopped (latched)             no further writes until clear_stop(user_present=True) + arm()
  any          --disconnect()--> disconnected                  caches and seed cleared

Differences from the vendored NexArmFollower (static facts from commit 1c34c47): connect() there
calls configure() which enables torque; here torque is enabled only by arm() with user_present=True.
The physical stop policy (hold position vs. torque off, gravity handling) is NOT decided here: stop()
only latches the software side and records what it did; it must be settled on site (R03).
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .command_guard import CommandGuard, GuardResult, JointLimits, SeedResult
from .protocol import FrameError, parse_position_reply
from .state_validity import StateSample, StateValidator

STATES = ("disconnected", "connected", "armed", "stopped")
# guard rejection reasons that latch a stop (data no longer trustworthy) instead of just skipping one tick
LATCHING_REASON_PREFIXES = ("observation_stale", "observation_not_usable", "consumer_clock", "sample_clock_invalid", "generation_mismatch", "no_valid_seed", "no_valid_measurement")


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
    state: str = field(default="disconnected", init=False)
    torque_on: bool = field(default=False, init=False)
    events: list[FollowerEvent] = field(default_factory=list, init=False)
    writes: int = field(default=0, init=False)
    _consecutive_rejections: int = field(default=0, init=False)
    _last_sample: StateSample | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if len(self.joint_names) != len(self.limits):
            raise ValueError("joint_names and limits must have the same length")
        self.validator = StateValidator(self.joint_names, clock=self.clock, **self.validator_kwargs)
        self.guard = CommandGuard(list(self.limits), **self.guard_kwargs)

    # ------------------------------------------------------------------ helpers
    def _log(self, kind: str, detail: str = "") -> None:
        self.events.append(FollowerEvent(self.clock(), kind, detail))

    @property
    def generation(self) -> int:
        return self.validator.generation

    @property
    def last_sample(self) -> StateSample | None:
        return self._last_sample

    # ------------------------------------------------------------------ lifecycle
    def connect(self) -> int:
        """Open the transport and enter bridge mode. Torque stays OFF. Clears every cache (new generation)."""
        if self.state != "disconnected":
            raise RuntimeError(f"connect() in state {self.state}")
        self.bus.open()
        self.bus.enter_bridge()
        gen = self.validator.reset()
        self.guard.reset()
        self._last_sample = None
        self._consecutive_rejections = 0
        self.torque_on = False
        self.state = "connected"
        self._log("connect", f"generation={gen}; torque stays off")
        return gen

    def disconnect(self, disable_torque: bool = True) -> None:
        """Leave bridge mode and close. Caches and seed are cleared so nothing survives a reconnect."""
        if self.state == "disconnected":
            return
        if self.torque_on and disable_torque:
            self.bus.set_torque(False)
            self.torque_on = False
            self._log("torque_off", "on disconnect (gravity handling policy pending on site)")
        try:
            self.bus.exit_bridge()
        finally:
            self.bus.close()
        self.validator.reset()
        self.guard.reset()
        self._last_sample = None
        self.state = "disconnected"
        self._log("disconnect", "caches and seed cleared")

    def stop(self, reason: str) -> None:
        """Latch a software stop: no further writes. Torque is left as it is (physical policy undecided, R03)."""
        self.state = "stopped"
        self._log("stop", reason)

    def clear_stop(self, user_present: bool) -> None:
        if self.state != "stopped":
            return
        if user_present is not True:
            raise PermissionError("clear_stop requires user_present=True")
        self.guard.reset()
        self._consecutive_rejections = 0
        self.state = "connected"
        self._log("clear_stop", "guard unseeded; arm() required again")

    # ------------------------------------------------------------------ reading
    def read_state(self, now: float | None = None) -> StateSample:
        """One CMD 96 round trip through the STRICT parser and the validator. Never raises on bad data."""
        if self.state == "disconnected":
            raise RuntimeError("read_state() while disconnected")
        raw = self.bus.request_positions()
        decoded, err = (None, "timeout") if raw is None else parse_position_reply(raw)
        if err is not None:
            self._log("frame_error", str(err.value if isinstance(err, FrameError) else err))
        sample = self.validator.update_from_decoded(decoded, now=now)
        self._last_sample = sample
        return sample

    # ------------------------------------------------------------------ arming / commanding
    def arm(self, sample: StateSample, now: float, user_present: bool) -> SeedResult:
        """Enable torque and seed the guard from a fresh, full-integrity, same-generation sample. Needs user_present=True."""
        if self.state != "connected":
            return SeedResult(False, f"arm_in_state_{self.state}", None)
        if user_present is not True:
            return SeedResult(False, "user_not_present", None)
        if sample.generation != self.validator.generation:
            res = SeedResult(False, f"generation_mismatch:sample={sample.generation},validator={self.validator.generation}", None)
            self._log("arm_rejected", res.reason or "")
            return res
        res = self.guard.seed_from_sample(sample, now)
        if not res.accepted:
            self._log("arm_rejected", res.reason or "")
            return res
        self.bus.set_torque(True)
        self.torque_on = True
        self.state = "armed"
        self._consecutive_rejections = 0
        self._log("armed", f"seed={res.seed} generation={res.generation}")
        return res

    def command(self, target: Sequence[float], sample: StateSample, now: float) -> GuardResult:
        """Write a guarded target. Rejections never write; data-trust rejections latch a stop."""
        if self.state != "armed":
            return GuardResult(None, tuple(float(x) for x in target) if len(target) == len(self.limits) else (), (False,) * len(self.limits), (False,) * len(self.limits), f"command_in_state_{self.state}", self.guard.limits_measured, self.guard.seeded)
        res = self.guard.guard_sample(target, sample, now)
        if res.rejected_reason is not None:
            self._consecutive_rejections += 1
            self._log("command_rejected", res.rejected_reason)
            if res.rejected_reason.startswith(LATCHING_REASON_PREFIXES) or self._consecutive_rejections >= self.max_consecutive_rejections:
                self.stop(res.rejected_reason)
            return res
        self._consecutive_rejections = 0
        self.bus.write_positions(list(res.sent))  # type: ignore[arg-type]
        self.writes += 1
        return res
