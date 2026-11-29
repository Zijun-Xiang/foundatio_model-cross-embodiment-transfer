"""Joint-state validity contract (SUP-01, FR1-01/03, FR2-01/02).

The vendored NexArmFollower.get_observation replaces readings <= 5 or >= 4090 with the
previous frame but returns only numbers: no validity flag, no last-valid time, the first
frame is returned unchanged even when corrupt, and the cache survives disconnect/reconnect.

StateValidator wraps a raw reading (or None for a failed read) and returns, per joint:
    raw                 the value as read (or None)
    value               the value to use downstream (or None when rejected)
    valid               True only for a fresh, in-range, full-integrity reading
    substituted         True when value is a carried-over previous valid value
    last_valid_time     monotonic time of the last FRESH valid reading; substitution never
                        refreshes it
    reason              short code for logging

Policy:
  * A corrupt first frame is rejected (value None), never returned as 0 / 4095.
  * Substitution is allowed only while the previous valid value is younger than max_stale_s
    AND fewer than max_consecutive_substitutions have happened in a row.
  * reset() must be called on connect, reconnect and episode start: it clears the cache AND
    increments `generation`, so samples from before a reset can be told apart (FR2-02).
  * A jump larger than max_delta between consecutive valid readings is flagged, not rejected.
  * Clock: `now` must be a finite number and must not run backwards. An invalid clock rejects the
    whole frame and touches NO cache.
  * Integrity: readings with integrity != "full" (legacy_short, diagnostic, unknown) are never
    `valid`; they may bridge a gap by substitution of the previous FULL-integrity value, but the
    sample's motion_ok / training_ok are False. update_from_decoded() derives the integrity from
    the parser result type so a DiagnosticPositions can never be fed in as "full".

Age: StateSample.age_or_reason(now) validates the CONSUMER clock too: now must be finite and
must not be earlier than the sample time or any joint's last valid measurement; otherwise no
age is returned and the reason names the clock problem (FR2-02).
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

POSITION_MIN = 0
POSITION_MAX = 4095
INTEGRITY_FULL = "full"
INTEGRITY_LEVELS = (INTEGRITY_FULL, "legacy_short", "diagnostic", "unknown")


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


@dataclass(frozen=True)
class JointSample:
    name: str
    raw: int | None
    value: int | None
    valid: bool
    substituted: bool
    last_valid_time: float | None
    jump: bool
    reason: str


@dataclass(frozen=True)
class StateSample:
    t: float
    joints: tuple[JointSample, ...]
    all_valid: bool            # every joint is a fresh valid reading (full integrity, valid clock)
    usable: bool               # every joint has a value (fresh or substituted within limits)
    any_substituted: bool
    rejected: tuple[str, ...]  # joint names with value None
    integrity: str = INTEGRITY_FULL
    clock_ok: bool = True
    clock_reason: str | None = None
    generation: int = 0        # validator generation at the time of the sample (increments on reset)

    @property
    def motion_ok(self) -> bool:
        """May feed the command guard: valid clock, full integrity, every joint has a value."""
        return self.clock_ok and self.integrity == INTEGRITY_FULL and self.usable

    @property
    def training_ok(self) -> bool:
        """May be stored as a training observation: fresh, full-integrity reading on every joint."""
        return self.clock_ok and self.integrity == INTEGRITY_FULL and self.all_valid

    def values(self) -> list[int | None]:
        return [j.value for j in self.joints]

    def age_or_reason(self, now: Any) -> tuple[float | None, str | None]:
        """(age, None) or (None, reason). Age = now - oldest last-valid measurement.

        The consumer clock `now` must be finite and must not precede the sample time or any
        joint's last valid measurement time (FR2-02); a sample with an invalid clock or a joint
        without any valid measurement has no age."""
        if not self.clock_ok:
            return None, f"sample_clock_invalid:{self.clock_reason}"
        if not _is_number(now) or not math.isfinite(now):
            return None, "consumer_clock_non_finite"
        if now < self.t:
            return None, f"consumer_clock_before_sample:{now}<{self.t}"
        times = [j.last_valid_time for j in self.joints]
        if any(t is None for t in times):
            return None, "no_valid_measurement"
        newest = max(times)  # type: ignore[type-var]
        if now < newest:
            return None, f"consumer_clock_before_measurement:{now}<{newest}"
        return now - min(times), None  # type: ignore[type-var]

    def age_s(self, now: Any) -> float | None:
        """Age of the oldest last-valid measurement, or None if the consumer clock or the sample is invalid."""
        return self.age_or_reason(now)[0]

    def as_dict(self) -> dict[str, float]:
        if not self.usable:
            raise ValueError(f"state not usable; rejected joints: {self.rejected}")
        return {f"{j.name}.pos": float(j.value) for j in self.joints}  # type: ignore[arg-type]


@dataclass
class StateValidator:
    joint_names: Sequence[str]
    corrupt_margin: int = 5
    max_delta: int = 300
    max_stale_s: float = 0.25
    max_consecutive_substitutions: int = 3
    clock: Callable[[], float] = time.monotonic
    _last_value: list[int | None] = field(default_factory=list, init=False)
    _last_valid_time: list[float | None] = field(default_factory=list, init=False)
    _consecutive_subst: list[int] = field(default_factory=list, init=False)
    _last_time: float | None = field(default=None, init=False)
    _frames_seen: int = field(default=0, init=False)
    _generation: int = field(default=-1, init=False)

    def __post_init__(self) -> None:
        names = list(self.joint_names)
        if not names or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
            raise ValueError("joint_names must be non-empty, unique strings")
        if not isinstance(self.corrupt_margin, int) or isinstance(self.corrupt_margin, bool) or not (0 <= self.corrupt_margin < (POSITION_MAX - POSITION_MIN) // 2):
            raise ValueError("corrupt_margin must be an int in [0, 2047)")
        if not isinstance(self.max_delta, int) or isinstance(self.max_delta, bool) or self.max_delta <= 0:
            raise ValueError("max_delta must be a positive integer")
        if not _is_number(self.max_stale_s) or not math.isfinite(self.max_stale_s) or self.max_stale_s <= 0:
            raise ValueError("max_stale_s must be a finite positive number")
        if not isinstance(self.max_consecutive_substitutions, int) or isinstance(self.max_consecutive_substitutions, bool) or self.max_consecutive_substitutions < 0:
            raise ValueError("max_consecutive_substitutions must be a non-negative integer")
        self.reset()

    def reset(self) -> int:
        """Clear every cache and start a new generation (connect / reconnect / episode start). Returns the generation."""
        n = len(self.joint_names)
        self._last_value = [None] * n
        self._last_valid_time = [None] * n
        self._consecutive_subst = [0] * n
        self._last_time = None
        self._frames_seen = 0
        self._generation += 1
        return self._generation

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def frames_seen(self) -> int:
        return self._frames_seen

    @property
    def last_time(self) -> float | None:
        return self._last_time

    def _is_corrupt(self, v) -> tuple[bool, str]:
        if v is None:
            return True, "no_reading"
        if not _is_number(v):
            return True, "not_numeric"
        if math.isnan(v) or math.isinf(v):
            return True, "nan_or_inf"
        if v < POSITION_MIN or v > POSITION_MAX:
            return True, "out_of_range"
        if v <= POSITION_MIN + self.corrupt_margin or v >= POSITION_MAX - self.corrupt_margin:
            return True, "corrupt_margin"
        return False, "ok"

    def _clock_problem(self, t) -> str | None:
        if not _is_number(t) or not math.isfinite(t):
            return "clock_non_finite"
        if self._last_time is not None and t < self._last_time:
            return f"clock_backwards:{t}<{self._last_time}"
        return None

    @staticmethod
    def _raw_int(r) -> int | None:
        if r is None or not _is_number(r) or not math.isfinite(r):
            return None
        return int(round(r))

    def update_from_decoded(self, decoded: Any, now: float | None = None) -> StateSample:
        """Feed a parser result. Integrity is derived from the object, never from the caller:
        DecodedPositions with payload_verified -> 'full'; DiagnosticPositions (or anything else) -> 'diagnostic'/'unknown'."""
        if decoded is None:
            return self.update(None, now=now, integrity=INTEGRITY_FULL)
        tname = type(decoded).__name__
        if tname == "DecodedPositions" and getattr(decoded, "payload_verified", False) is True and getattr(decoded, "integrity", None) == INTEGRITY_FULL:
            integrity = INTEGRITY_FULL
        elif tname == "DiagnosticPositions":
            integrity = "diagnostic"
        else:
            integrity = "unknown"
        return self.update(list(decoded.raw), now=now, integrity=integrity)

    def update(self, raw: Sequence[int | float | None] | None, now: float | None = None, integrity: str = INTEGRITY_FULL) -> StateSample:
        if integrity not in INTEGRITY_LEVELS:
            raise ValueError(f"integrity must be one of {INTEGRITY_LEVELS}")
        t = self.clock() if now is None else now
        self._frames_seen += 1
        n = len(self.joint_names)
        if raw is None:
            raw_list: list = [None] * n
        else:
            raw_list = list(raw)
            if len(raw_list) != n:
                raise ValueError(f"expected {n} joint values, got {len(raw_list)}")

        clock_reason = self._clock_problem(t)
        if clock_reason is not None:
            joints = tuple(
                JointSample(name, self._raw_int(raw_list[i]), None, False, False, self._last_valid_time[i], False, f"rejected:{clock_reason}")
                for i, name in enumerate(self.joint_names)
            )
            return StateSample(
                t=t if _is_number(t) else float("nan"), joints=joints, all_valid=False, usable=False, any_substituted=False,
                rejected=tuple(self.joint_names), integrity=integrity, clock_ok=False, clock_reason=clock_reason, generation=self._generation,
            )
        self._last_time = t
        weak = integrity != INTEGRITY_FULL

        joints_out: list[JointSample] = []
        for i, name in enumerate(self.joint_names):
            r = raw_list[i]
            corrupt, reason = self._is_corrupt(r)
            if not corrupt and weak:
                corrupt, reason = True, f"weak_integrity:{integrity}"
            prev_v, prev_t = self._last_value[i], self._last_valid_time[i]
            if not corrupt:
                ri = int(round(r))
                jump = prev_v is not None and abs(ri - prev_v) > self.max_delta
                self._last_value[i] = ri
                self._last_valid_time[i] = t
                self._consecutive_subst[i] = 0
                joints_out.append(JointSample(name, ri, ri, True, False, t, jump, "jump" if jump else "ok"))
                continue
            raw_int = self._raw_int(r)
            can_substitute = (
                prev_v is not None
                and prev_t is not None
                and (t - prev_t) <= self.max_stale_s
                and self._consecutive_subst[i] < self.max_consecutive_substitutions
            )
            if can_substitute:
                self._consecutive_subst[i] += 1
                joints_out.append(JointSample(name, raw_int, prev_v, False, True, prev_t, False, f"substituted:{reason}"))
            else:
                if prev_v is None:
                    why = reason
                elif prev_t is not None and (t - prev_t) > self.max_stale_s:
                    why = "stale"
                else:
                    why = "too_many_substitutions"
                joints_out.append(JointSample(name, raw_int, None, False, False, prev_t, False, f"rejected:{why}"))

        rejected = tuple(j.name for j in joints_out if j.value is None)
        return StateSample(
            t=t, joints=tuple(joints_out), all_valid=all(j.valid for j in joints_out), usable=not rejected,
            any_substituted=any(j.substituted for j in joints_out), rejected=rejected, integrity=integrity,
            clock_ok=True, clock_reason=None, generation=self._generation,
        )
