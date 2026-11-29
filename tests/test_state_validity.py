"""Fault-injection tests for the joint-state validity contract (SUP-01, FR1-01, FR1-03). Pure software."""
import math

import pytest

from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.state_validity import StateValidator


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(**kw):
    clk = Clock()
    return StateValidator(JOINT_NAMES, clock=clk, **kw), clk


# ----------------------------------------------------------------------------- substitution contract (round 1)
def test_first_frame_corrupt_is_rejected_not_returned_as_zero():
    v, _ = make()
    s = v.update([0] * 6)
    assert not s.usable and not s.motion_ok and not s.training_ok
    assert s.values() == [None] * 6
    assert all(j.reason == "rejected:corrupt_margin" for j in s.joints)


def test_substitution_keeps_value_but_not_time():
    v, clk = make(max_stale_s=1.0)
    s0 = v.update([2048] * 6)
    assert s0.all_valid and s0.training_ok and s0.joints[0].last_valid_time == 100.0
    clk.t = 100.05
    s1 = v.update([0] * 6)
    clk.t = 100.10
    s2 = v.update([4095] * 6)
    for s in (s1, s2):
        assert s.usable and s.motion_ok and not s.all_valid and not s.training_ok and s.any_substituted
        assert s.values() == [2048] * 6
        assert s.joints[0].last_valid_time == 100.0  # NOT refreshed by substitution
        assert s.joints[0].raw in (0, 4095)
    assert s2.age_s(100.10) == pytest.approx(0.10)  # age counts from the last REAL measurement


def test_too_many_consecutive_substitutions_rejects():
    v, clk = make(max_stale_s=10.0, max_consecutive_substitutions=2)
    v.update([2048] * 6)
    for _ in range(2):
        clk.t += 0.05
        assert v.update([0] * 6).usable
    clk.t += 0.05
    s = v.update([0] * 6)
    assert not s.usable and s.joints[0].reason == "rejected:too_many_substitutions"


def test_stale_previous_value_is_not_substituted():
    v, clk = make(max_stale_s=0.25)
    v.update([2048] * 6)
    clk.t += 0.5
    s = v.update(None)  # read timeout
    assert not s.usable and s.joints[0].reason == "rejected:stale"


def test_reset_clears_cache_after_reconnect():
    v, clk = make(max_stale_s=10.0)
    v.update([2048] * 6)
    v.reset()
    clk.t += 0.01
    s = v.update([0] * 6)
    assert not s.usable and not s.any_substituted
    assert v.last_time == clk.t  # reset also forgets the previous clock


def test_valid_reading_resets_substitution_counter_and_refreshes_time():
    v, clk = make(max_stale_s=10.0, max_consecutive_substitutions=1)
    v.update([2048] * 6)
    clk.t += 0.05
    v.update([0] * 6)
    clk.t += 0.05
    s = v.update([2100] * 6)
    assert s.all_valid and s.joints[0].last_valid_time == clk.t
    clk.t += 0.05
    assert v.update([0] * 6).usable


def test_jump_flagged_not_rejected():
    v, clk = make(max_delta=300)
    v.update([2048] * 6)
    clk.t += 0.05
    s = v.update([2048, 2048, 2048, 2048, 2048, 1500])
    assert s.all_valid and s.joints[5].jump and s.joints[5].reason == "jump"
    assert not s.joints[0].jump


def test_nan_and_out_of_range_rejected():
    v, _ = make()
    s = v.update([float("nan"), 5000, -3, 2048, 2048, 2048])
    assert s.joints[0].reason == "rejected:nan_or_inf"
    assert s.joints[1].reason == "rejected:out_of_range"
    assert s.joints[2].reason == "rejected:out_of_range"
    assert s.joints[3].valid


def test_as_dict_matches_vendor_key_format():
    v, _ = make()
    d = v.update([2048] * 6).as_dict()
    assert set(d) == {f"{n}.pos" for n in JOINT_NAMES}


# ----------------------------------------------------------------------------- clock validation (FR1-01)
@pytest.mark.parametrize("bad_now", [float("nan"), float("inf"), float("-inf"), "100", True])
def test_invalid_clock_rejects_frame_and_touches_no_cache(bad_now):
    # note: now=None is the documented "use the configured clock" sentinel, not an invalid time
    v, clk = make(max_stale_s=10.0)
    v.update([2048] * 6, now=100.0)
    s = v.update([2100] * 6, now=bad_now)
    assert not s.clock_ok and s.clock_reason == "clock_non_finite"
    assert not s.usable and not s.motion_ok and not s.training_ok and s.values() == [None] * 6
    assert all(j.reason == "rejected:clock_non_finite" for j in s.joints)
    assert v.last_time == 100.0
    # cache untouched: a later good frame substitutes the OLD value 2048 with time 100.0
    s2 = v.update([0] * 6, now=100.1)
    assert s2.values() == [2048] * 6 and s2.joints[0].last_valid_time == 100.0


def test_backwards_clock_rejects_and_does_not_update_last_valid_time():
    v, _ = make(max_stale_s=10.0)
    v.update([2048] * 6, now=100.0)
    s = v.update([0] * 6, now=99.0)
    assert not s.clock_ok and s.clock_reason.startswith("clock_backwards")
    assert not s.usable and s.joints[0].last_valid_time == 100.0
    s_valid = v.update([2100] * 6, now=99.5)  # still earlier than 100 -> still rejected
    assert not s_valid.clock_ok and s_valid.values() == [None] * 6
    assert v.last_time == 100.0
    ok = v.update([2100] * 6, now=100.2)
    assert ok.all_valid and ok.joints[0].last_valid_time == 100.2


def test_equal_timestamp_is_not_backwards():
    v, _ = make()
    v.update([2048] * 6, now=100.0)
    s = v.update([2050] * 6, now=100.0)
    assert s.clock_ok and s.all_valid


def test_age_is_none_without_measurement_or_with_bad_now():
    v, _ = make()
    s = v.update([0] * 6, now=100.0)
    assert s.age_s(100.1) is None
    s2 = v.update([2048] * 6, now=100.2)
    assert s2.age_s(float("nan")) is None
    assert s2.age_s(100.25) == pytest.approx(0.05)


# ----------------------------------------------------------------------------- integrity propagation (FR1-03)
def test_weak_integrity_reading_is_never_valid_and_never_updates_cache():
    v, _ = make(max_stale_s=10.0)
    v.update([2048] * 6, now=100.0)
    s = v.update([2100] * 6, now=100.05, integrity="legacy_short")
    assert s.integrity == "legacy_short"
    assert not s.all_valid and not s.training_ok and not s.motion_ok
    assert s.usable and s.any_substituted and s.values() == [2048] * 6  # bridged by the last FULL reading
    assert s.joints[0].reason == "substituted:weak_integrity:legacy_short"
    assert s.joints[0].last_valid_time == 100.0
    nxt = v.update([2100] * 6, now=100.1)
    assert nxt.all_valid and nxt.joints[0].last_valid_time == 100.1


def test_weak_integrity_first_frame_rejected():
    v, _ = make()
    s = v.update([2048] * 6, now=100.0, integrity="unknown")
    assert not s.usable and s.joints[0].reason == "rejected:weak_integrity:unknown"


def test_unknown_integrity_label_raises():
    v, _ = make()
    with pytest.raises(ValueError):
        v.update([2048] * 6, now=100.0, integrity="trust_me")


# ----------------------------------------------------------------------------- configuration validation
@pytest.mark.parametrize(
    "kw",
    [
        {"max_stale_s": 0.0},
        {"max_stale_s": float("nan")},
        {"max_stale_s": -1.0},
        {"max_delta": 0},
        {"corrupt_margin": -1},
        {"corrupt_margin": 3000},
        {"max_consecutive_substitutions": -1},
    ],
)
def test_bad_configuration_rejected(kw):
    with pytest.raises(ValueError):
        StateValidator(JOINT_NAMES, **kw)


def test_duplicate_or_empty_joint_names_rejected():
    with pytest.raises(ValueError):
        StateValidator(["a", "a"])
    with pytest.raises(ValueError):
        StateValidator([])


def test_wrong_dimension_raises():
    v, _ = make()
    with pytest.raises(ValueError):
        v.update([2048] * 5)
    assert math.isfinite(v.clock())
