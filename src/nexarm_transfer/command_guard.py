"""Outgoing command guard (guide section 3: reject NaN/Inf/stale/timeout, rate-limit by measured range).

This is a pure software limiter. It does not replace firmware limits (CMD 56 semantics are
unverified, see R02) and it does not know real joint limits until they are measured on site.
Until then `JointLimits.measured` is False and the guard only enforces the raw 0..4095 range
plus the configured per-tick delta.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

POSITION_MIN = 0
POSITION_MAX = 4095


@dataclass(frozen=True)
class JointLimits:
    name: str
    lo: int = POSITION_MIN
    hi: int = POSITION_MAX
    measured: bool = False  # True only after an on-site limit measurement is recorded


@dataclass(frozen=True)
class GuardResult:
    sent: tuple[int, ...] | None       # what may be written (clamped, rate-limited, rounded) or None if rejected
    requested: tuple[float, ...]
    clamped: tuple[bool, ...]
    rate_limited: tuple[bool, ...]
    rejected_reason: str | None
    limits_measured: bool


@dataclass
class CommandGuard:
    limits: Sequence[JointLimits]
    max_delta_per_tick: int = 150
    max_observation_age_s: float = 0.2
    _last_sent: list[int] | None = field(default=None, init=False)

    def reset(self, current_positions: Sequence[int] | None = None) -> None:
        """Clear the command history (episode start / reconnect). Optionally seed with measured positions."""
        self._last_sent = list(int(p) for p in current_positions) if current_positions is not None else None

    @property
    def limits_measured(self) -> bool:
        return all(l.measured for l in self.limits)

    def guard(self, target: Sequence[float], observation_age_s: float | None, observation_usable: bool) -> GuardResult:
        req = tuple(float(x) for x in target)
        n = len(self.limits)
        if len(req) != n:
            return GuardResult(None, req, (False,) * n, (False,) * n, f"dimension {len(req)} != {n}", self.limits_measured)
        if not observation_usable:
            return GuardResult(None, req, (False,) * n, (False,) * n, "observation_not_usable", self.limits_measured)
        if observation_age_s is None or observation_age_s > self.max_observation_age_s:
            return GuardResult(None, req, (False,) * n, (False,) * n, f"observation_stale:{observation_age_s}", self.limits_measured)
        if any(not math.isfinite(x) for x in req):
            return GuardResult(None, req, (False,) * n, (False,) * n, "non_finite_target", self.limits_measured)

        out: list[int] = []
        clamped: list[bool] = []
        rate: list[bool] = []
        for i, lim in enumerate(self.limits):
            v = int(round(req[i]))
            c = max(lim.lo, min(lim.hi, v))
            clamped.append(c != v)
            if self._last_sent is not None:
                prev = self._last_sent[i]
                step = max(-self.max_delta_per_tick, min(self.max_delta_per_tick, c - prev))
                limited = prev + step
                rate.append(limited != c)
                c = limited
            else:
                rate.append(False)
            out.append(c)
        self._last_sent = out
        return GuardResult(tuple(out), req, tuple(clamped), tuple(rate), None, self.limits_measured)
