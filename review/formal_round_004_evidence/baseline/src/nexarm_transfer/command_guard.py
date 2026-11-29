"""Outgoing command guard (guide section 3; CODEX-01/02, FR1-01/02, FR2-02).

Pure software limiter in front of any follower write. It does not replace firmware limits
(CMD 56 semantics are unverified, R02) and it does not know real joint limits until they are
measured on site (JointLimits.measured stays False and is echoed in every result).

Contract:
  * configuration is validated on construction (0 <= lo <= hi <= 4095, delta > 0, finite age > 0)
  * no command is produced without a VALID measured seed: correct dimension, finite, inside the
    configured limits. An invalid seed is rejected, never clamped to a boundary.
  * observation age must be a finite number in [0, max_observation_age_s]; NaN, Inf, negative and
    missing ages are rejected regardless of what the caller passes as observation_usable
  * the accepted output satisfies BOTH the position limits and the per-tick delta
  * rejected commands never move the reference (last_sent)
  * guard_sample() / seed_from_sample() take a StateSample and derive usability (motion_ok /
    training_ok), the age (StateSample.age_or_reason with consumer-clock validation, FR2-02) and
    the session generation themselves: a sample from another validator generation (before a
    reconnect / episode reset) is rejected and the seed is dropped
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

POSITION_MIN = 0
POSITION_MAX = 4095


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


@dataclass(frozen=True)
class JointLimits:
    name: str
    lo: int = POSITION_MIN
    hi: int = POSITION_MAX
    measured: bool = False  # True only after an on-site limit measurement is recorded

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("joint name required")
        if not (isinstance(self.lo, int) and isinstance(self.hi, int)) or isinstance(self.lo, bool) or isinstance(self.hi, bool):
            raise ValueError(f"{self.name}: lo/hi must be integers")
        if not (POSITION_MIN <= self.lo <= self.hi <= POSITION_MAX):
            raise ValueError(f"{self.name}: require {POSITION_MIN} <= lo <= hi <= {POSITION_MAX}, got lo={self.lo} hi={self.hi}")


@dataclass(frozen=True)
class SeedResult:
    accepted: bool
    reason: str | None
    seed: tuple[int, ...] | None
    generation: int | None = None


@dataclass(frozen=True)
class GuardResult:
    sent: tuple[int, ...] | None
    requested: tuple[float, ...]
    clamped: tuple[bool, ...]
    rate_limited: tuple[bool, ...]
    rejected_reason: str | None
    limits_measured: bool
    seeded: bool


@dataclass
class CommandGuard:
    limits: Sequence[JointLimits]
    max_delta_per_tick: int = 150
    max_observation_age_s: float = 0.2
    _last_sent: list[int] | None = field(default=None, init=False)
    _seed_generation: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if len(self.limits) == 0:
            raise ValueError("at least one JointLimits entry required")
        if not all(isinstance(l, JointLimits) for l in self.limits):
            raise ValueError("limits must be JointLimits instances")
        names = [l.name for l in self.limits]
        if len(set(names)) != len(names):
            raise ValueError("duplicate joint names in limits")
        if not isinstance(self.max_delta_per_tick, int) or isinstance(self.max_delta_per_tick, bool) or self.max_delta_per_tick <= 0:
            raise ValueError("max_delta_per_tick must be a positive integer")
        if not _is_number(self.max_observation_age_s) or not math.isfinite(self.max_observation_age_s) or self.max_observation_age_s <= 0:
            raise ValueError("max_observation_age_s must be a finite positive number")

    # ------------------------------------------------------------------ properties
    @property
    def n(self) -> int:
        return len(self.limits)

    @property
    def seeded(self) -> bool:
        return self._last_sent is not None

    @property
    def seed_generation(self) -> int | None:
        return self._seed_generation

    @property
    def last_sent(self) -> tuple[int, ...] | None:
        return tuple(self._last_sent) if self._last_sent is not None else None

    @property
    def limits_measured(self) -> bool:
        return all(l.measured for l in self.limits)

    # ------------------------------------------------------------------ validation helpers
    def _validate_seed(self, seed: Any) -> str | None:
        try:
            vals = [x for x in seed]
        except TypeError:
            return "seed_not_a_sequence"
        if len(vals) != self.n:
            return f"seed_dimension:{len(vals)}!={self.n}"
        if not all(_is_number(v) for v in vals):
            return "seed_not_numeric"
        if any(not math.isfinite(float(v)) for v in vals):
            return "seed_non_finite"
        for v, lim in zip(vals, self.limits):
            if not (lim.lo <= float(v) <= lim.hi):
                return f"seed_out_of_limits:{lim.name}={v} not in [{lim.lo},{lim.hi}]"
        return None

    def _validate_age(self, age: Any) -> str | None:
        if age is None:
            return "observation_age_missing"
        if not _is_number(age):
            return "observation_age_not_numeric"
        if not math.isfinite(age):
            return "observation_age_non_finite"
        if age < 0:
            return "observation_age_negative"
        if age > self.max_observation_age_s:
            return f"observation_stale:{age}"
        return None

    # ------------------------------------------------------------------ seeding
    def reset(self, measured_positions: Sequence[float] | None = None, generation: int | None = None) -> SeedResult:
        """Clear the command history and optionally seed from a measurement. Invalid seeds are REJECTED, never clamped."""
        self._last_sent = None
        self._seed_generation = None
        if measured_positions is None:
            return SeedResult(False, "unseeded", None)
        why = self._validate_seed(measured_positions)
        if why is not None:
            return SeedResult(False, why, None)
        self._last_sent = [int(round(float(x))) for x in measured_positions]
        self._seed_generation = generation
        return SeedResult(True, None, tuple(self._last_sent), generation)

    def seed_from_sample(self, sample: Any, now: float) -> SeedResult:
        """Seed from a StateSample: requires a fresh, fully valid, full-integrity sample within max age (consumer clock validated)."""
        self._last_sent = None
        self._seed_generation = None
        if not getattr(sample, "training_ok", False):
            return SeedResult(False, "sample_not_fully_valid", None)
        age, reason = sample.age_or_reason(now)
        if reason is not None:
            return SeedResult(False, reason, None)
        why = self._validate_age(age)
        if why is not None:
            return SeedResult(False, why, None)
        return self.reset(sample.values(), generation=getattr(sample, "generation", None))

    # ------------------------------------------------------------------ guarding
    def guard(self, target: Sequence[float], observation_age_s: Any, observation_usable: bool) -> GuardResult:
        try:
            req = tuple(float(x) for x in target)
        except (TypeError, ValueError):
            req = ()
        n = self.n
        none = (False,) * n

        def rej(reason: str) -> GuardResult:
            return GuardResult(None, req, none, none, reason, self.limits_measured, self.seeded)

        if len(req) != n:
            return rej(f"dimension:{len(req)}!={n}")
        if self._last_sent is None:
            return rej("no_valid_seed")
        if observation_usable is not True:
            return rej("observation_not_usable")
        why = self._validate_age(observation_age_s)
        if why is not None:
            return rej(why)
        if any(not math.isfinite(x) for x in req):
            return rej("non_finite_target")

        d = self.max_delta_per_tick
        out: list[int] = []
        clamped: list[bool] = []
        rate: list[bool] = []
        for i, lim in enumerate(self.limits):
            v = int(round(req[i]))
            c = max(lim.lo, min(lim.hi, v))
            clamped.append(c != v)
            prev = self._last_sent[i]
            step = max(-d, min(d, c - prev))
            limited = prev + step
            rate.append(limited != c)
            if not (lim.lo <= limited <= lim.hi) or abs(limited - prev) > d:
                return rej(f"internal_constraint_violation:{lim.name}")
            out.append(limited)
        self._last_sent = out
        return GuardResult(tuple(out), req, tuple(clamped), tuple(rate), None, self.limits_measured, True)

    def guard_sample(self, target: Sequence[float], sample: Any, now: float) -> GuardResult:
        """Guard using a StateSample: usability = sample.motion_ok, age from age_or_reason(now), same generation as the seed."""
        req = tuple(float(x) for x in target) if len(target) == self.n else ()
        none = (False,) * self.n

        def rej(reason: str) -> GuardResult:
            return GuardResult(None, req, none, none, reason, self.limits_measured, self.seeded)

        if self._last_sent is None:
            return rej("no_valid_seed")
        if not getattr(sample, "motion_ok", False):
            return rej("observation_not_usable")
        gen = getattr(sample, "generation", None)
        if self._seed_generation is not None and gen != self._seed_generation:
            return rej(f"generation_mismatch:sample={gen},seed={self._seed_generation}")
        age, reason = sample.age_or_reason(now)
        if reason is not None:
            return rej(reason)
        return self.guard(target, age, True)
