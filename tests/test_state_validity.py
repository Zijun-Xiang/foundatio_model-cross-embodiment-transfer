"""Fault-injection tests for the joint-state validity contract (SUP-01). Pure software."""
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


def test_first_frame_corrupt_is_rejected_not_returned_as_zero():
    v, _ = make()
    s = v.update([0] * 6)
    assert not s.usable
    assert s.values() == [None] * 6
    assert all(j.reason == "rejected:corrupt_margin" for j in s.joints)


def test_substitution_keeps_value_but_not_time():
    v, clk = make(max_stale_s=1.0)
    s0 = v.update([2048] * 6)
    assert s0.all_valid and s0.joints[0].last_valid_time == 100.0
    clk.t = 100.05
    s1 = v.update([0] * 6)
    clk.t = 100.10
    s2 = v.update([4095] * 6)
    for s in (s1, s2):
        assert s.usable and not s.all_valid and s.any_substituted
        assert s.values() == [2048] * 6
        assert s.joints[0].last_valid_time == 100.0  # NOT refreshed by substitution
        assert s.joints[0].raw in (0, 4095)


def test_too_many_consecutive_substitutions_rejects():
    v, clk = make(max_stale_s=10.0, max_consecutive_substitutions=2)
    v.update([2048] * 6)
    for i in range(2):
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
    v.reset()  # reconnect / episode start
    clk.t += 0.01
    s = v.update([0] * 6)
    assert not s.usable and not s.any_substituted  # vendor driver would silently return 2048 here


def test_valid_reading_resets_substitution_counter_and_refreshes_time():
    v, clk = make(max_stale_s=10.0, max_consecutive_substitutions=1)
    v.update([2048] * 6)
    clk.t += 0.05
    v.update([0] * 6)
    clk.t += 0.05
    s = v.update([2100] * 6)
    assert s.all_valid and s.joints[0].last_valid_time == clk.t
    clk.t += 0.05
    assert v.update([0] * 6).usable  # counter was reset by the valid frame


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
