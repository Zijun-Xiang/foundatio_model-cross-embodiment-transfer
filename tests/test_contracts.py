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


def _seeded_guard():
    g = _guard()
    assert g.reset([2048] * 6).accepted
    return g


def test_guard_rejects_nan_inf_target_stale_and_unusable():
    g = _seeded_guard()
    assert g.guard([float("nan")] + [2048] * 5, 0.01, True).rejected_reason == "non_finite_target"
    assert g.guard([float("inf")] + [2048] * 5, 0.01, True).rejected_reason == "non_finite_target"
    assert g.guard([2048] * 6, 0.5, True).rejected_reason.startswith("observation_stale")
    assert g.guard([2048] * 6, None, True).rejected_reason == "observation_age_missing"
    assert g.guard([2048] * 6, 0.01, False).rejected_reason == "observation_not_usable"
    assert g.guard([2048] * 6, 0.01, "yes").rejected_reason == "observation_not_usable"
    assert g.guard([2048] * 5, 0.01, True).rejected_reason.startswith("dimension")
    assert g.last_sent == (2048,) * 6  # rejected commands never move the reference


@pytest.mark.parametrize("age, reason", [
    (float("nan"), "observation_age_non_finite"),
    (float("inf"), "observation_age_non_finite"),
    (float("-inf"), "observation_age_non_finite"),
    (-1.0, "observation_age_negative"),
    (-1e-9, "observation_age_negative"),
    ("0.01", "observation_age_not_numeric"),
    (True, "observation_age_not_numeric"),
])
def test_guard_rejects_invalid_observation_age_even_if_caller_says_usable(age, reason):
    """CODEX-01 / FR1-01: observation_usable=True must never substitute for a valid age."""
    g = _seeded_guard()
    r = g.guard([2100] * 6, age, True)
    assert r.sent is None and r.rejected_reason == reason


def test_guard_accepts_zero_and_boundary_age():
    g = _seeded_guard()
    assert g.guard([2100] * 6, 0.0, True).rejected_reason is None
    assert g.guard([2100] * 6, 0.2, True).rejected_reason is None  # == max_observation_age_s


def test_guard_unseeded_first_command_rejected():
    """CODEX-02 / FR1-02: no seed -> no command (previously the first command bypassed the delta limiter)."""
    g = _guard()
    r = g.guard([3000] * 6, 0.01, True)
    assert r.sent is None and r.rejected_reason == "no_valid_seed" and r.seeded is False


def test_guard_seed_validation_rejects_instead_of_clamping():
    lim = [JointLimits("joint", lo=1000, hi=3000)]
    g = CommandGuard(lim, max_delta_per_tick=150, max_observation_age_s=0.2)
    assert g.reset([100]).reason.startswith("seed_out_of_limits")
    assert g.guard([2000], 0.0, True).rejected_reason == "no_valid_seed"   # was: sent 250 (<lo) before the fix
    assert g.reset([3001]).reason.startswith("seed_out_of_limits")
    assert g.reset([]).reason.startswith("seed_dimension")
    assert g.reset([2000, 2000]).reason.startswith("seed_dimension")
    assert g.reset([float("nan")]).reason == "seed_non_finite"
    assert g.reset(["2000"]).reason == "seed_not_numeric"
    assert g.reset(None).reason == "unseeded"
    assert not g.seeded
    ok = g.reset([2000])
    assert ok.accepted and ok.seed == (2000,)
    r = g.guard([3000], 0.0, True)
    assert r.sent == (2150,) and r.rate_limited[0] and not r.clamped[0]
    assert 1000 <= r.sent[0] <= 3000


def test_guard_output_satisfies_position_and_rate_constraints_from_valid_seed():
    lim = [JointLimits("j", lo=1000, hi=3000)]
    g = CommandGuard(lim, max_delta_per_tick=100, max_observation_age_s=0.2)
    assert g.reset([2950]).accepted
    for target in (5000, 3000, -10, 2949, 2951):
        r = g.guard([target], 0.0, True)
        assert r.rejected_reason is None
        assert 1000 <= r.sent[0] <= 3000
        assert abs(r.sent[0] - g.last_sent[0]) <= 100  # last_sent already updated; identity check
    # walk down from 2950 toward the lower limit: never below lo, never more than 100 per tick
    prev = g.last_sent[0]
    for _ in range(30):
        r = g.guard([0], 0.0, True)
        assert r.rejected_reason is None and 1000 <= r.sent[0] <= 3000 and prev - r.sent[0] <= 100
        prev = r.sent[0]
    assert prev == 1000


def test_guard_clamps_and_rate_limits():
    g = _seeded_guard()
    r = g.guard([5000, 2048, 2048, 2048, 2048, -10], 0.01, True)
    assert r.rejected_reason is None
    assert r.sent[0] == 2148 and r.clamped[0] and r.rate_limited[0]   # clamp 4095 then step +100
    assert r.sent[5] == 1948 and r.clamped[5] and r.rate_limited[5]   # clamp 0 then step -100
    assert not r.limits_measured  # limits are unmeasured defaults -> must stay visible in logs
    r2 = g.guard([2148] * 6, 0.01, True)
    assert r2.sent[0] == 2148 and not r2.rate_limited[0]


@pytest.mark.parametrize("kwargs", [
    dict(lo=3000, hi=1000),
    dict(lo=-1, hi=1000),
    dict(lo=0, hi=4096),
    dict(lo=1000.0, hi=3000),
])
def test_joint_limits_validation(kwargs):
    with pytest.raises(ValueError):
        JointLimits("j", **kwargs)


@pytest.mark.parametrize("kwargs", [
    dict(max_delta_per_tick=0),
    dict(max_delta_per_tick=-5),
    dict(max_delta_per_tick=1.5),
    dict(max_observation_age_s=0),
    dict(max_observation_age_s=float("nan")),
    dict(max_observation_age_s=float("inf")),
    dict(max_observation_age_s=-0.1),
])
def test_guard_configuration_validation(kwargs):
    with pytest.raises(ValueError):
        CommandGuard([JointLimits(n) for n in C.JOINT_NAMES], **kwargs)
    with pytest.raises(ValueError):
        CommandGuard([])
    with pytest.raises(ValueError):
        CommandGuard([JointLimits("a"), JointLimits("a")])


def test_guard_sample_integration_with_state_validator():
    """Age comes from the sample's oldest last-valid time; weak integrity / bad clock are not usable."""
    from nexarm_transfer.state_validity import StateValidator

    v = StateValidator(C.JOINT_NAMES, max_stale_s=1.0)
    g = _guard()
    s0 = v.update([2048] * 6, now=100.0)
    assert g.seed_from_sample(s0, now=100.01).accepted
    assert g.guard_sample([2100] * 6, s0, now=100.1).rejected_reason is None
    assert g.guard_sample([2100] * 6, s0, now=100.5).rejected_reason.startswith("observation_stale")
    s_sub = v.update([0] * 6, now=100.05)                 # substituted -> ages from 100.0
    assert s_sub.motion_ok and g.guard_sample([2100] * 6, s_sub, now=100.15).rejected_reason is None
    assert g.guard_sample([2100] * 6, s_sub, now=100.3).rejected_reason.startswith("observation_stale")
    s_weak = v.update([2100] * 6, now=100.1, integrity="legacy_short")
    assert g.guard_sample([2100] * 6, s_weak, now=100.11).rejected_reason == "observation_not_usable"
    s_clock = v.update([2100] * 6, now=float("nan"))
    assert g.guard_sample([2100] * 6, s_clock, now=100.12).rejected_reason == "observation_not_usable"
    assert not g.seed_from_sample(s_weak, now=100.11).accepted
    assert not g.seed_from_sample(s_sub, now=100.06).accepted   # substituted is not a fresh full measurement


def test_guard_sample_rejects_consumer_clock_problems_without_moving_last_sent():
    """FR2-02: consumer clock earlier than the sample or any joint measurement -> reject, last_sent untouched."""
    from nexarm_transfer.state_validity import StateValidator

    v = StateValidator(C.JOINT_NAMES, max_stale_s=10.0)
    g = _guard()
    s0 = v.update([2048] * 6, now=100.0)
    assert g.seed_from_sample(s0, now=100.0).accepted and g.last_sent == (2048,) * 6
    # mixed: joint 0 substituted (old time 100.0), others fresh at 100.1
    s_mixed = v.update([0, 2100, 2100, 2100, 2100, 2100], now=100.1)
    r = g.guard_sample([2100] * 6, s_mixed, now=100.05)   # after the oldest measurement but before the sample time
    assert r.sent is None and r.rejected_reason.startswith("consumer_clock_before") and g.last_sent == (2048,) * 6
    r = g.guard_sample([2100] * 6, s_mixed, now=99.0)
    assert r.rejected_reason.startswith("consumer_clock_before_sample") and g.last_sent == (2048,) * 6
    for bad in (float("nan"), float("inf"), None, "100"):
        r = g.guard_sample([2100] * 6, s_mixed, now=bad)
        assert r.sent is None and r.rejected_reason == "consumer_clock_non_finite" and g.last_sent == (2048,) * 6
    ok = g.guard_sample([2100] * 6, s_mixed, now=100.1)    # legal: consumer at the sample time, age 0.1 from the oldest real measurement
    assert ok.rejected_reason is None and g.last_sent != (2048,) * 6
    assert g.guard_sample([2100] * 6, s_mixed, now=100.25).rejected_reason.startswith("observation_stale")   # 0.25 > 0.2
    # seeding also validates the consumer clock
    assert g.seed_from_sample(s0, now=99.0).reason.startswith("consumer_clock_before_sample")
    assert not g.seeded


def test_guard_rejects_samples_from_a_previous_generation():
    """FR2-02 / reconnect: after validator.reset() the old seed and old samples are no longer acceptable."""
    from nexarm_transfer.state_validity import StateValidator

    v = StateValidator(C.JOINT_NAMES, max_stale_s=10.0)
    g = _guard()
    s_old = v.update([2048] * 6, now=100.0)
    assert g.seed_from_sample(s_old, now=100.0).accepted and g.seed_generation == s_old.generation
    v.reset()  # reconnect / episode boundary
    s_new = v.update([2060] * 6, now=100.1)
    r = g.guard_sample([2100] * 6, s_new, now=100.15)
    assert r.sent is None and r.rejected_reason.startswith("generation_mismatch") and g.last_sent == (2048,) * 6
    r_old = g.guard_sample([2100] * 6, s_old, now=100.15)   # the pre-reset sample is still same-generation as the seed but stale data from before reset
    assert r_old.rejected_reason is None or r_old.rejected_reason.startswith("observation_stale")
    assert g.seed_from_sample(s_new, now=100.2).accepted and g.seed_generation == s_new.generation
    assert g.guard_sample([2100] * 6, s_new, now=100.2).rejected_reason is None
    assert g.guard_sample([2100] * 6, s_old, now=100.25).rejected_reason.startswith("generation_mismatch")
