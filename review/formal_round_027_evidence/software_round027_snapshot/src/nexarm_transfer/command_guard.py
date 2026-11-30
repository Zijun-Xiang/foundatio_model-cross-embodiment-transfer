"""Outgoing command guard (guide section 3; CODEX-01/02, FR1-01/02, FR2-02, FR4-01/03/06).

Pure software limiter in front of any follower write. It does not replace firmware limits
(CMD 56 semantics are unverified, R02) and it does not know real joint limits until they are
measured on site (JointLimits.measured stays False and is echoed in every result).

Round 6 contract:
  * propose() computes a candidate (clamp + per-tick delta from the committed reference) WITHOUT
    touching the reference; commit(candidate) moves the reference ONLY after the transport has
    accepted the write (FR4-01). guard() = propose + commit is kept for pure-numeric tests and is
    documented as such; the wrapper never uses it.
  * all target parsing is side-effect free: non-sequence, non-numeric, bool, NaN/Inf and wrong
    dimension come back as structured rejections, never as exceptions (FR4-06).
  * the seed is bound to the StateValidator's session token (issuer + generation) and to the sample
    sequence number; guard_sample() rejects samples from another issuer/session (FR4-03) and ages
    the sample with StateSample.age_or_reason (consumer clock validated, FR2-02).
  * invalidate() drops the reference and session (write failure, transport fault, stop).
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


def parse_target(target: Any, n: int) -> tuple[tuple[float, ...] | None, str | None]:
    """Side-effect-free parse: (values, None) or (None, reason). Never raises (FR4-06 / FR6-04): collection and float
    conversion failures (e.g. OverflowError for huge ints, generators that raise) become structured reasons."""
    if isinstance(target, (str, bytes, bytearray, dict)) or target is None:
        return None, "target_not_a_sequence"
    try:
        items = list(target)
    except Exception as e:  # noqa: BLE001
        return None, f"target_not_a_sequence:{type(e).__name__}"
    if len(items) != n:
        return None, f"dimension:{len(items)}!={n}"
    if not all(_is_number(v) for v in items):
        return None, "target_not_numeric"
    try:
        vals = tuple(float(v) for v in items)
    except Exception as e:  # noqa: BLE001
        return None, f"target_not_convertible:{type(e).__name__}"
    if any(not math.isfinite(v) for v in vals):
        return None, "non_finite_target"
    return vals, None


@dataclass(frozen=True)
class JointLimits:
    name: str
    lo: int = POSITION_MIN
    hi: int = POSITION_MAX
    measured: bool = False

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
    session: str | None = None


@dataclass(frozen=True)
class GuardResult:
    sent: tuple[int, ...] | None       # the CANDIDATE (propose) or the committed target (guard)
    requested: tuple[float, ...]
    clamped: tuple[bool, ...]
    rate_limited: tuple[bool, ...]
    rejected_reason: str | None
    limits_measured: bool
    seeded: bool
    committed: bool = False


@dataclass
class CommandGuard:
    limits: Sequence[JointLimits]
    max_delta_per_tick: int = 150
    max_observation_age_s: float = 0.2
    _reference: list[int] | None = field(default=None, init=False)
    _session: str | None = field(default=None, init=False)
    _seed_seq: int | None = field(default=None, init=False)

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
        return self._reference is not None

    @property
    def session(self) -> str | None:
        return self._session

    @property
    def seed_generation(self) -> int | None:  # kept for compatibility with round-4 callers
        if self._session is None:
            return None
        try:
            return int(self._session.rsplit(":", 1)[1])
        except (ValueError, IndexError):
            return None

    @property
    def last_sent(self) -> tuple[int, ...] | None:
        return tuple(self._reference) if self._reference is not None else None

    @property
    def limits_measured(self) -> bool:
        return all(l.measured for l in self.limits)

    # ------------------------------------------------------------------ validation helpers
    def _validate_seed(self, seed: Any) -> str | None:
        vals, why = parse_target(seed, self.n)
        if why is not None:
            return "seed_" + {"target_not_a_sequence": "not_a_sequence", "target_not_numeric": "not_numeric", "non_finite_target": "non_finite"}.get(why, why)
        for v, lim in zip(vals, self.limits):
            if not (lim.lo <= v <= lim.hi):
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

    # ------------------------------------------------------------------ seeding / invalidation
    def invalidate(self) -> None:
        """Drop the reference, session and seed sequence (write failure, fault, stop, disconnect)."""
        self._reference = None
        self._session = None
        self._seed_seq = None

    def reset(self, measured_positions: Sequence[float] | None = None, session: str | None = None, seq: int | None = None) -> SeedResult:
        """Clear the history and optionally seed from a validated measurement. Invalid seeds are rejected, never clamped."""
        self.invalidate()
        if measured_positions is None:
            return SeedResult(False, "unseeded", None)
        why = self._validate_seed(measured_positions)
        if why is not None:
            return SeedResult(False, why, None)
        self._reference = [int(round(float(x))) for x in measured_positions]
        self._session = session
        self._seed_seq = seq
        return SeedResult(True, None, tuple(self._reference), session)

    def seed_from_sample(self, sample: Any, now: float) -> SeedResult:
        """Seed from a StateSample: fresh, fully valid, full-integrity, consumer clock valid. Binds the sample's session token."""
        self.invalidate()
        if not getattr(sample, "training_ok", False):
            return SeedResult(False, "sample_not_fully_valid", None)
        age, reason = sample.age_or_reason(now)
        if reason is not None:
            return SeedResult(False, reason, None)
        why = self._validate_age(age)
        if why is not None:
            return SeedResult(False, why, None)
        return self.reset(sample.values(), session=getattr(sample, "session", None), seq=getattr(sample, "seq", None))

    # ------------------------------------------------------------------ propose / commit
    def propose(self, target: Any, observation_age_s: Any, observation_usable: bool) -> GuardResult:
        """Compute a candidate without moving the reference. Pure, side-effect free."""
        n = self.n
        none = (False,) * n
        vals, why = parse_target(target, n)
        req = vals if vals is not None else ()

        def rej(reason: str) -> GuardResult:
            return GuardResult(None, req, none, none, reason, self.limits_measured, self.seeded)

        if why is not None:
            return rej(why)
        if self._reference is None:
            return rej("no_valid_seed")
        if observation_usable is not True:
            return rej("observation_not_usable")
        age_why = self._validate_age(observation_age_s)
        if age_why is not None:
            return rej(age_why)
        d = self.max_delta_per_tick
        out: list[int] = []
        clamped: list[bool] = []
        rate: list[bool] = []
        for i, lim in enumerate(self.limits):
            v = int(round(req[i]))
            c = max(lim.lo, min(lim.hi, v))
            clamped.append(c != v)
            prev = self._reference[i]
            step = max(-d, min(d, c - prev))
            limited = prev + step
            rate.append(limited != c)
            if not (lim.lo <= limited <= lim.hi) or abs(limited - prev) > d:
                return rej(f"internal_constraint_violation:{lim.name}")
            out.append(limited)
        return GuardResult(tuple(out), req, tuple(clamped), tuple(rate), None, self.limits_measured, True, committed=False)

    def commit(self, candidate: GuardResult) -> GuardResult:
        """Move the reference to a candidate that the transport has ACCEPTED. Refuses rejected or stale candidates."""
        if candidate.rejected_reason is not None or candidate.sent is None:
            raise ValueError("cannot commit a rejected candidate")
        if self._reference is None:
            raise ValueError("cannot commit without a seed (guard was invalidated)")
        if len(candidate.sent) != self.n:
            raise ValueError("candidate dimension mismatch")
        d = self.max_delta_per_tick
        for i, lim in enumerate(self.limits):
            if not (lim.lo <= candidate.sent[i] <= lim.hi) or abs(candidate.sent[i] - self._reference[i]) > d:
                raise ValueError(f"candidate no longer consistent with the reference ({lim.name})")
        self._reference = list(candidate.sent)
        return GuardResult(candidate.sent, candidate.requested, candidate.clamped, candidate.rate_limited, None, self.limits_measured, True, committed=True)

    def guard(self, target: Any, observation_age_s: Any, observation_usable: bool) -> GuardResult:
        """propose + commit in one call. For pure-numeric tests only: a real wrapper must commit after the bus write."""
        cand = self.propose(target, observation_age_s, observation_usable)
        if cand.rejected_reason is not None:
            return cand
        return self.commit(cand)

    def propose_sample(self, target: Any, sample: Any, now: float) -> GuardResult:
        """Candidate from a StateSample: motion_ok, same issuer/session as the seed, consumer clock validated."""
        n = self.n
        none = (False,) * n
        vals, why = parse_target(target, n)
        req = vals if vals is not None else ()

        def rej(reason: str) -> GuardResult:
            return GuardResult(None, req, none, none, reason, self.limits_measured, self.seeded)

        if why is not None:
            return rej(why)
        if self._reference is None:
            return rej("no_valid_seed")
        if not getattr(sample, "motion_ok", False):
            return rej("observation_not_usable")
        sess = getattr(sample, "session", None)
        if self._session is not None and sess != self._session:
            return rej(f"session_mismatch:sample={sess},seed={self._session}")
        if self._seed_seq is not None and getattr(sample, "seq", None) is not None and sample.seq < self._seed_seq:
            return rej(f"sample_older_than_seed:{sample.seq}<{self._seed_seq}")
        age, reason = sample.age_or_reason(now)
        if reason is not None:
            return rej(reason)
        return self.propose(target, age, True)

    def guard_sample(self, target: Any, sample: Any, now: float) -> GuardResult:
        """propose_sample + commit (pure-numeric tests only)."""
        cand = self.propose_sample(target, sample, now)
        if cand.rejected_reason is not None:
            return cand
        return self.commit(cand)
