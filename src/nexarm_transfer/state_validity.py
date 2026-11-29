"""Joint-state validity contract (addresses SUP-01).

The vendored NexArmFollower.get_observation replaces readings <= 5 or >= 4090 with the
previous frame but returns only numbers: no validity flag, no last-valid time, the first
frame is returned unchanged even when corrupt, and the cache survives disconnect/reconnect.

StateValidator wraps a raw reading (or None for a failed read) and returns, per joint:
    raw                 the value as read (or None)
    value               the value to use downstream (or None when rejected)
    valid               True only for a fresh in-range reading
    substituted         True when value is a carried-over previous valid value
    last_valid_time     monotonic time of the last FRESH valid reading; substitution never
                        refreshes it
    reason              short code for logging

Policy:
  * A corrupt first frame is rejected (value None), never returned as 0 / 4095.
  * Substitution is allowed only while the previous valid value is younger than max_stale_s
    AND fewer than max_consecutive_substitutions have happened in a row.
  * reset() must be called on connect, reconnect and episode start (clears the cache).
  * A jump larger than max_delta between consecutive valid readings is flagged, not rejected:
    a real slip looks the same as a packet error and the decision belongs to the caller.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

POSITION_MIN = 0
POSITION_MAX = 4095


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
    all_valid: bool            # every joint is a fresh valid reading
    usable: bool               # every joint has a value (fresh or substituted within limits)
    any_substituted: bool
    rejected: tuple[str, ...]  # joint names with value None

    def values(self) -> list[int | None]:
        return [j.value for j in self.joints]

    def as_dict(self) -> dict[str, float]:
        """Mapping like the vendor observation (name.pos -> float). Raises if not usable."""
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
    _frames_seen: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        n = len(self.joint_names)
        self._last_value = [None] * n
        self._last_valid_time = [None] * n
        self._consecutive_subst = [0] * n
        self._frames_seen = 0

    @property
    def frames_seen(self) -> int:
        return self._frames_seen

    def _is_corrupt(self, v: int | float | None) -> tuple[bool, str]:
        if v is None:
            return True, "no_reading"
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return True, "nan_or_inf"
        if v < POSITION_MIN or v > POSITION_MAX:
            return True, "out_of_range"
        if v <= POSITION_MIN + self.corrupt_margin or v >= POSITION_MAX - self.corrupt_margin:
            return True, "corrupt_margin"
        return False, "ok"

    def update(self, raw: Sequence[int | float | None] | None, now: float | None = None) -> StateSample:
        t = self.clock() if now is None else now
        self._frames_seen += 1
        n = len(self.joint_names)
        if raw is None:
            raw_list: list[int | float | None] = [None] * n
        else:
            if len(raw) != n:
                raise ValueError(f"expected {n} joint values, got {len(raw)}")
            raw_list = list(raw)

        joints: list[JointSample] = []
        for i, name in enumerate(self.joint_names):
            r = raw_list[i]
            corrupt, reason = self._is_corrupt(r)
            prev_v, prev_t = self._last_value[i], self._last_valid_time[i]
            if not corrupt:
                ri = int(round(r))  # type: ignore[arg-type]
                jump = prev_v is not None and abs(ri - prev_v) > self.max_delta
                self._last_value[i] = ri
                self._last_valid_time[i] = t
                self._consecutive_subst[i] = 0
                joints.append(JointSample(name, ri, ri, True, False, t, jump, "jump" if jump else "ok"))
                continue
            raw_int = None if r is None or (isinstance(r, float) and not math.isfinite(r)) else int(round(r))
            can_substitute = (
                prev_v is not None
                and prev_t is not None
                and (t - prev_t) <= self.max_stale_s
                and self._consecutive_subst[i] < self.max_consecutive_substitutions
            )
            if can_substitute:
                self._consecutive_subst[i] += 1
                # NOTE: _last_valid_time is deliberately NOT refreshed.
                joints.append(JointSample(name, raw_int, prev_v, False, True, prev_t, False, f"substituted:{reason}"))
            else:
                why = reason if prev_v is None else ("stale" if prev_t is not None and (t - prev_t) > self.max_stale_s else "too_many_substitutions")
                joints.append(JointSample(name, raw_int, None, False, False, prev_t, False, f"rejected:{why}"))

        rejected = tuple(j.name for j in joints if j.value is None)
        return StateSample(
            t=t,
            joints=tuple(joints),
            all_valid=all(j.valid for j in joints),
            usable=not rejected,
            any_substituted=any(j.substituted for j in joints),
            rejected=rejected,
        )
