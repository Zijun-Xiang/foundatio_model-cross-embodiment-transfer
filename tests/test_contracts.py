"""Known-value tests for naming, one-time mapping, normalization round trip and the command guard."""
import numpy as np
import pytest

from nexarm_transfer import contracts as C
from nexarm_transfer.command_guard import CommandGuard, JointLimits

SUPERVISOR_SAMPLE_IN = [1000, 1000, 2000, 3000, 2048, 1848]
SUPERVISOR_SAMPLE_OUT = [1000, 3096, 2000, 3000, 2048, 2033]


def test_joint_order_fixed():
    assert C.JOINT_NAMES == ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    assert C.single_arm_feature_names()[1] == "shoulder_lift.pos"
    assert C.single_arm_feature_names()[5] == "gripper.pos"


def test_vendor_joint_names_match_if_importable():
    r = C.vendor_joint_names_match()
    assert r in (True, None)


def test_mapping_matches_supervisor_sample():
    assert C.map_leader_once(SUPERVISOR_SAMPLE_IN) == SUPERVISOR_SAMPLE_OUT


def test_mapping_matches_vendor_function_if_importable():
    try:
        from lerobot.motors.nexarm.nexarm import map_leader_to_follower
    except Exception:  # noqa: BLE001
        pytest.skip("vendor driver not importable in this environment")
    rng = np.random.default_rng(0)
    for _ in range(200):
        raw = rng.integers(0, 4096, size=6).tolist()
        assert C.map_leader_once(raw) == map_leader_to_follower(raw)


def test_double_mapping_is_detectable_and_wrong():
    once = C.map_leader_once(SUPERVISOR_SAMPLE_IN)
    twice = C.map_leader_once(once)
    assert twice[1] == SUPERVISOR_SAMPLE_IN[1]  # mirror undone -> wrong direction on real arm
    assert twice[5] == 2773 and twice[5] != once[5]  # gripper remapped a second time -> wrong opening
    assert C.looks_double_mapped(SUPERVISOR_SAMPLE_IN, twice)
    assert not C.looks_double_mapped(SUPERVISOR_SAMPLE_IN, once)


def test_dual_arm_names_and_order():
    names = C.dual_arm_feature_names()
    assert len(names) == 12
    assert names[0] == "left_shoulder_pan.pos" and names[5] == "left_gripper.pos"
    assert names[6] == "right_shoulder_pan.pos" and names[11] == "right_gripper.pos"
    left = [1, 2, 3, 4, 5, 6]
    right = [11, 12, 13, 14, 15, 16]
    vec = C.join_dual(left, right)
    assert C.split_dual(vec) == (left, right)
    with pytest.raises(ValueError):
        C.split_dual(vec[:11])


def test_meanstd_roundtrip_asymmetric_12dim_with_padding():
    rng = np.random.default_rng(1)
    names = C.dual_arm_feature_names()
    # asymmetric per-dimension distributions so that a wrong dim mapping would not cancel out
    means = np.linspace(500, 3500, 12)
    stds = np.linspace(5, 400, 12)
    samples = rng.normal(means, stds, size=(5000, 12))
    ms = C.MeanStd.from_samples(samples, names)
    x = np.array([[1000, 3096, 2000, 3000, 2048, 2033, 1100, 3000, 2100, 2900, 2000, 1500]], dtype=float)
    z = ms.normalize(x)
    assert z.shape == (1, 12)
    assert not np.allclose(z[0, :6], z[0, 6:])  # left/right really differ after normalization
    padded, mask = C.pad_to_max(z)
    assert padded.shape == (1, 32) and mask.sum() == 12 and np.all(padded[0, 12:] == 0)
    back = ms.unnormalize(C.unpad(padded, mask))
    assert np.allclose(back, x, atol=1e-9)


def test_base_model_6dim_stats_cannot_be_applied_to_12dim():
    names6 = C.single_arm_feature_names()
    ms6 = C.MeanStd(np.zeros(6), np.ones(6), tuple(names6))
    with pytest.raises(ValueError):
        ms6.normalize(np.zeros((1, 12)))


def test_constant_dimension_does_not_divide_by_zero():
    names = C.single_arm_feature_names()
    s = np.tile(np.array([2048, 2048, 2048, 2048, 2048, 1500.0]), (10, 1))
    ms = C.MeanStd.from_samples(s, names)
    assert np.all(np.isfinite(ms.normalize(s)))


def _guard():
    return CommandGuard([JointLimits(n) for n in C.JOINT_NAMES], max_delta_per_tick=100, max_observation_age_s=0.2)


def test_guard_rejects_nan_inf_stale_and_unusable():
    g = _guard()
    assert g.guard([float("nan")] + [2048] * 5, 0.01, True).rejected_reason == "non_finite_target"
    assert g.guard([float("inf")] + [2048] * 5, 0.01, True).rejected_reason == "non_finite_target"
    assert g.guard([2048] * 6, 0.5, True).rejected_reason.startswith("observation_stale")
    assert g.guard([2048] * 6, None, True).rejected_reason.startswith("observation_stale")
    assert g.guard([2048] * 6, 0.01, False).rejected_reason == "observation_not_usable"
    assert g.guard([2048] * 5, 0.01, True).rejected_reason.startswith("dimension")


def test_guard_clamps_and_rate_limits():
    g = _guard()
    g.reset([2048] * 6)
    r = g.guard([5000, 2048, 2048, 2048, 2048, -10], 0.01, True)
    assert r.rejected_reason is None
    assert r.sent[0] == 2148 and r.clamped[0] and r.rate_limited[0]   # clamp 4095 then step +100
    assert r.sent[5] == 1948 and r.clamped[5] and r.rate_limited[5]   # clamp 0 then step -100
    assert not r.limits_measured  # limits are unmeasured defaults -> must stay visible in logs
    r2 = g.guard([2148] * 6, 0.01, True)
    assert r2.sent[0] == 2148 and not r2.rate_limited[0]


def test_guard_first_command_without_seed_is_not_rate_limited():
    g = _guard()
    r = g.guard([3000] * 6, 0.01, True)
    assert r.sent == (3000,) * 6 and not any(r.rate_limited)
