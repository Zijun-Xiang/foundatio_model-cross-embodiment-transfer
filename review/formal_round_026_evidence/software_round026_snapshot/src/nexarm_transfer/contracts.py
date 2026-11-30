"""State / action contracts for single-arm (6) and dual-arm (12) NexArm (SUP-03, SUP-04, R04, R05).

Facts taken from the vendored driver at commit 1c34c47 (static reading, hardware unverified):
  * JOINT_NAMES order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
  * values are raw absolute servo targets 0..4095 (not radians, not deltas)
  * NexArmLeader.get_action() already returns map_leader_to_follower(raw_leader):
        idx1 shoulder_lift  -> 4096 - p          (mirror; an involution, so applying it twice
                                                   silently undoes it)
        idx5 gripper        -> 2833 + (p-2048)*4 clamped to [1195, 2833]
  * NexArmFollower.send_action() rounds, clamps to 0..4095, writes, and returns what it wrote.

Contract implemented here:
  Stage A  raw_leader   : as read from the leader bus (audit only, never trained on)
  Stage B  mapped       : map_leader_once(raw_leader)   -- the ONLY mapping call
  Stage C  limited      : after CommandGuard (clamp / rate-limit / round)
  Stage D  sent         : what the follower actually wrote (== limited unless the bus rejects)
  Training action       = Stage D ; observation.state = follower's own measured positions.

Dual arm: left six then right six, feature names prefixed "left_" / "right_".
Normalization: MEAN_STD per dimension from the TARGET dataset's training split, padded to 32
with an explicit mask; the base model's 6-dim stats are never reused for a 12-dim target.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

JOINT_NAMES: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
POSITION_MIN = 0
POSITION_MAX = 4095
GRIPPER_FOLLOWER_RANGE = (1195, 2833)
ARM_PREFIXES: tuple[str, str] = ("left", "right")
MAX_PADDED_DIM = 32


def vendor_joint_names_match() -> bool | None:
    """True/False if the vendored driver is importable and its JOINT_NAMES match; None if not importable."""
    try:
        from lerobot.motors.nexarm.nexarm import JOINT_NAMES as VENDOR_NAMES  # pyserial import happens here
    except Exception:  # noqa: BLE001
        return None
    return tuple(VENDOR_NAMES) == JOINT_NAMES


# ----------------------------------------------------------------------------- naming
def single_arm_feature_names() -> list[str]:
    return [f"{j}.pos" for j in JOINT_NAMES]


def dual_arm_feature_names(prefixes: Sequence[str] = ARM_PREFIXES) -> list[str]:
    if len(prefixes) != 2:
        raise ValueError("exactly two arm prefixes expected")
    return [f"{p}_{j}.pos" for p in prefixes for j in JOINT_NAMES]


def join_dual(left: Sequence[float], right: Sequence[float]) -> list[float]:
    if len(left) != 6 or len(right) != 6:
        raise ValueError("each arm contributes exactly 6 values")
    return [*left, *right]


def split_dual(vec: Sequence[float]) -> tuple[list[float], list[float]]:
    if len(vec) != 12:
        raise ValueError("dual-arm vector must have 12 values")
    return list(vec[:6]), list(vec[6:])


# ----------------------------------------------------------------------------- leader mapping
def map_leader_once(raw_leader: Sequence[float]) -> list[int]:
    """Reference implementation of the vendor mapping (identical arithmetic to nexarm.py)."""
    if len(raw_leader) != 6:
        raise ValueError("leader vector must have 6 values")
    out: list[int] = []
    for idx, pos in enumerate(raw_leader):
        p = max(POSITION_MIN, min(POSITION_MAX, int(round(pos))))
        if idx == 1:
            p = 4096 - p
        elif idx == 5:
            p = 2833 + (p - 2048) * 4
            p = max(GRIPPER_FOLLOWER_RANGE[0], min(GRIPPER_FOLLOWER_RANGE[1], p))
        out.append(max(POSITION_MIN, min(POSITION_MAX, p)))
    return out


def looks_double_mapped(raw_leader: Sequence[float], candidate: Sequence[float]) -> bool:
    """Heuristic detector: if candidate equals map(map(raw)) but not map(raw), the mapping was applied twice.

    shoulder_lift mirror is an involution so a double application returns the raw value;
    the gripper remap saturates so a double application pins it to 2833.
    """
    once = map_leader_once(raw_leader)
    twice = map_leader_once(once)
    cand = [int(round(c)) for c in candidate]
    return cand == twice and cand != once


@dataclass(frozen=True)
class ActionRecord:
    raw_leader: tuple[int, ...]
    mapped: tuple[int, ...]
    limited: tuple[int, ...]
    sent: tuple[int, ...]

    def training_action(self) -> list[float]:
        return [float(v) for v in self.sent]


# ----------------------------------------------------------------------------- normalization
@dataclass(frozen=True)
class MeanStd:
    mean: np.ndarray
    std: np.ndarray
    names: tuple[str, ...]

    @staticmethod
    def from_samples(samples: np.ndarray, names: Sequence[str], eps: float = 1e-8) -> MeanStd:
        if samples.ndim != 2 or samples.shape[1] != len(names):
            raise ValueError("samples must be (N, D) with D == len(names)")
        mean = samples.mean(axis=0)
        std = samples.std(axis=0)
        std = np.where(std < eps, 1.0, std)  # constant dims: no division blow-up, documented
        return MeanStd(mean.astype(np.float64), std.astype(np.float64), tuple(names))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != len(self.names):
            raise ValueError(f"last dim {x.shape[-1]} != {len(self.names)} ({self.names[:2]}...)")
        return (x - self.mean) / self.std

    def unnormalize(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if z.shape[-1] != len(self.names):
            raise ValueError("dimension mismatch")
        return z * self.std + self.mean


def pad_to_max(x: np.ndarray, max_dim: int = MAX_PADDED_DIM) -> tuple[np.ndarray, np.ndarray]:
    """Zero-pad the last dim to max_dim and return (padded, mask) with mask True on real dims."""
    d = x.shape[-1]
    if d > max_dim:
        raise ValueError(f"{d} > {max_dim}")
    pad = [(0, 0)] * (x.ndim - 1) + [(0, max_dim - d)]
    mask = np.zeros(max_dim, dtype=bool)
    mask[:d] = True
    return np.pad(np.asarray(x, dtype=np.float64), pad), mask


def unpad(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.asarray(x)[..., mask]
