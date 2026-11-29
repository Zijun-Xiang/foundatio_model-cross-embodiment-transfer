"""Capture manager with fake devices (M3): identity/mode discipline, drop/duplicate accounting, freshness selection, sync reporting."""
import pytest

from nexarm_transfer.capture import CaptureManager, FakeFrameSource, Frame, ScheduledFrame, regular_schedule, validate_mode
from nexarm_transfer.fake_bus import FakeClock

ZED_MODES = [{"width": 1280, "height": 720, "fps": 30, "pixel_format": "BGRA"}, {"width": 672, "height": 376, "fps": 30, "pixel_format": "BGRA"}]
WRIST_MODES = [{"width": 640, "height": 480, "fps": 30, "pixel_format": "MJPG"}, {"width": 800, "height": 600, "fps": 15, "pixel_format": "YUYV"}]   # fake enumeration, NOT a claim about the real 0.5 MP cameras
GROUPS = {"zed": ["zed_left", "zed_right"], "wrist_left": ["wrist_left"], "wrist_right": ["wrist_right"]}


def open_before_frames(cm, clk, pref, lead_s=0.01):
    """Open the session `lead_s` BEFORE the fixture's first scheduled frame. Under the causal queue contract (FR18-01) a frame
    that is already available at the open instant is a pre-session frame and the open-time flush discards it, so a
    positive-path fixture must open before its frames exist; the equal-time counterexamples below keep the clock fixed."""
    t0 = clk.t
    clk.t = t0 - lead_s
    try:
        return cm.open_all(pref)
    finally:
        clk.t = t0


def prefer(width):
    def sel(role, modes):
        for m in modes:
            if m["width"] == width:
                return m
        return modes[0]
    return sel


def rig(clk, fps=20.0, n=200, start=100.0, **kw):
    def sched(start_s, offset, over):
        args = dict(start_s=start_s, fps=fps, n=n, device_offset_s=offset)
        args.update(over)
        return regular_schedule(**args)

    zl = FakeFrameSource("ZED-SN-0001-L", "zed_left", ZED_MODES, sched(start, 5.0, kw.get("zl", {})), clk)
    zr = FakeFrameSource("ZED-SN-0001-R", "zed_right", ZED_MODES, sched(start, 5.0, kw.get("zr", {})), clk)
    wl = FakeFrameSource("usb-1.2:wrist", "wrist_left", WRIST_MODES, sched(start + 0.004, 0.0, kw.get("wl", {})), clk)
    wr = FakeFrameSource("usb-1.3:wrist", "wrist_right", WRIST_MODES, sched(start + 0.011, 0.0, kw.get("wr", {})), clk)
    return CaptureManager([zl, zr, wl, wr], GROUPS, clock=clk, wall_clock=lambda: 1.7e9 + clk())


def run(cm, clk, fps=20.0, n=200, state_lag=0.002, max_age=0.06, max_skew=0.05):
    ticks = []
    for i in range(n):
        clk.t = 100.0 + i / fps + 0.02                         # control tick 20 ms after the nominal frame time
        cm.poll()
        ticks.append(cm.select_for_tick(state_sample_time_s=clk.t - state_lag, max_age_s=max_age, max_skew_s=max_skew))
    return ticks


# ----------------------------------------------------------------------------- identity / modes
def test_identities_and_roles_must_be_unique_and_every_role_needs_a_sync_group():
    clk = FakeClock(100.0)
    a = FakeFrameSource("same", "zed_left", ZED_MODES, [], clk)
    b = FakeFrameSource("same", "zed_right", ZED_MODES, [], clk)
    with pytest.raises(ValueError):
        CaptureManager([a, b], GROUPS, clock=clk)
    c = FakeFrameSource("other", "zed_left", ZED_MODES, [], clk)
    with pytest.raises(ValueError):
        CaptureManager([a, c], GROUPS, clock=clk)
    with pytest.raises(ValueError):
        CaptureManager([a], {"zed": ["zed_right"]}, clock=clk)          # zed_left has no declared group
    with pytest.raises(ValueError):
        CaptureManager([FakeFrameSource("", "zed_left", ZED_MODES, [], clk)], GROUPS, clock=clk)


def test_modes_are_enumerated_from_the_device_and_a_hardcoded_mode_is_refused():
    clk = FakeClock(100.0)
    cm = rig(clk)
    with pytest.raises(ValueError):
        cm.open_all(lambda role, modes: {"width": 640, "height": 480, "fps": 30, "pixel_format": "RGB"})   # not in the enumeration (format differs)
    cm2 = rig(FakeClock(100.0))
    modes = cm2.open_all(prefer(672))
    assert modes["zed_left"]["selected"] == {"width": 672, "height": 376, "fps": 30, "pixel_format": "BGRA"}
    assert modes["wrist_left"]["selected"]["width"] == 640 and len(modes["wrist_left"]["enumerated"]) == 2
    assert modes["wrist_left"]["identity"] == "usb-1.2:wrist"
    assert validate_mode({"width": 0, "height": 1, "fps": 1, "pixel_format": "x"}) == "mode_width_not_positive_int"
    assert validate_mode({"width": 1, "height": 1, "fps": float("nan"), "pixel_format": "x"}) == "mode_fps_not_positive"
    with pytest.raises(ValueError):
        CaptureManager([FakeFrameSource("x", "zed_left", [], [], clk)], GROUPS, clock=clk).open_all(prefer(672))   # no modes enumerated


# ----------------------------------------------------------------------------- accounting
def test_drops_and_duplicates_are_counted_and_duplicates_never_become_new_frames():
    clk = FakeClock(100.0)
    cm = rig(clk, zl={"drop_seqs": [10, 11, 50]}, wl={"duplicate_seqs": [3, 77]})
    open_before_frames(cm, clk, prefer(1280))
    ticks = run(cm, clk)
    rep = cm.report()["sources"]
    assert rep["zed_left"]["drops"] == 3 and rep["zed_left"]["frames"] == 197
    assert rep["wrist_left"]["duplicates_or_out_of_order_rejected"] == 2 and rep["wrist_left"]["frames"] == 200
    assert rep["zed_right"]["drops"] == 0 and rep["wrist_right"]["duplicates_or_out_of_order_rejected"] == 0
    # the duplicated seq 3 arrived again 0.3 frame later: the selected frame for wrist_left at that tick is still seq 3 with its ORIGINAL receive time
    t3 = ticks[3]["sources"]["wrist_left"]
    assert t3["seq"] == 3 and abs(t3["frame"].host_monotonic_s - (100.0 + 3 / 20 + 0.004)) < 1e-9
    assert any(e["kind"] == "duplicate_or_out_of_order_rejected" for e in cm.report()["events"])


def test_effective_fps_ages_and_skews_are_measured_not_assumed():
    clk = FakeClock(100.0)
    cm = rig(clk)
    open_before_frames(cm, clk, prefer(1280))
    ticks = run(cm, clk)
    rep = cm.report()["sources"]
    assert abs(rep["zed_left"]["effective_fps"] - 20.0) < 1e-6
    assert abs(rep["zed_left"]["age_p50_s"] - 0.02) < 1e-9 and abs(rep["wrist_right"]["age_p50_s"] - 0.009) < 1e-9
    assert abs(rep["wrist_right"]["image_state_skew_p50_s"] - 0.007) < 1e-9            # receive 11 ms after nominal, state 2 ms before the tick
    assert abs(rep["zed_left"]["device_to_host_offset_estimate_s"] - 5.0) < 1e-9
    assert "ESTIMATE" in rep["zed_left"]["offset_note"]
    assert all(t["complete"] for t in ticks)
    assert abs(ticks[5]["cross_group_receive_spread_s"] - 0.011) < 1e-9 and ticks[5]["sync_groups"]["zed"]["receive_spread_s"] == 0.0
    assert "NOT proven" in ticks[5]["sync_note"]


def test_stalled_camera_becomes_stale_and_missing_never_fabricated():
    clk = FakeClock(100.0)
    cm = rig(clk, wr={"n": 40})                                   # wrist_right freezes after 2 s
    cm.open_all(prefer(1280))
    ticks = run(cm, clk)
    late = ticks[100]["sources"]["wrist_right"]
    assert late["frame"] is None and late["reason"].startswith("stale") and late["seq"] == 39
    assert not ticks[100]["complete"] and ticks[10]["complete"]
    rep = cm.report()["sources"]["wrist_right"]
    assert rep["frames"] == 40 and rep["stale_selections"] == 159 and rep["effective_fps"] == pytest.approx(20.0)   # tick 40 still sees seq 39 at age 59 ms < 60 ms


def test_before_any_frame_selection_reports_missing_and_poll_requires_open():
    clk = FakeClock(99.0)
    cm = rig(clk)
    with pytest.raises(RuntimeError):
        cm.poll()
    cm.open_all(prefer(1280))
    cm.poll()
    t = cm.select_for_tick(None, 0.05)
    assert all(v["frame"] is None and v["reason"] == "no_frame_received_in_this_session" for v in t["sources"].values()) and not t["complete"]


def test_non_monotonic_device_time_and_bad_seq_are_flagged():
    clk = FakeClock(100.0)
    sched = [ScheduledFrame(100.0, 0, 10.0), ScheduledFrame(100.05, 1, 9.9), ScheduledFrame(100.1, "x", 10.1)]
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, sched, clk)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    open_before_frames(cm, clk, prefer(640))
    cm.poll()
    clk.t = 100.06
    cm.poll()
    clk.t = 100.11
    cm.poll()
    rep = cm.report()["sources"]["wrist_left"]
    assert rep["device_time_non_monotonic"] == 1 and rep["duplicates_or_out_of_order_rejected"] == 1 and rep["frames"] == 2


def test_owned_clock_backwards_is_refused_and_report_declares_fake_devices():
    clk = FakeClock(100.0)
    cm = rig(clk)
    cm.open_all(prefer(1280))
    cm.poll()
    cm.select_for_tick(None, 0.05)
    clk.t = 99.0
    with pytest.raises(RuntimeError):
        cm.select_for_tick(None, 0.05)
    with pytest.raises(ValueError):
        cm.select_for_tick(None, 0.0)
    r = cm.report()
    assert r["hardware_connected"] is False and "no external hardware trigger" in r["sync_statement"]
    assert cm.close_all() == {}
    assert all(not s.is_open for s in cm.sources.values())


def test_frame_dataclass_is_plain():
    f = Frame(1, b"x", None)
    assert f.seq == 1 and f.device_time_s is None


# ----------------------------------------------------------------------------- FR12-01: invalid stamps and invalid selection inputs
@pytest.mark.parametrize("bad", [99.0, 1000.0, float("nan"), float("inf")])
def test_invalid_driver_stamp_rejects_the_frame_instead_of_restamping_it(bad):
    clk = FakeClock(100.0)
    sched = [ScheduledFrame(100.0, 0, None, payload="good"), ScheduledFrame(100.005, 1, None, payload="bad", host_stamp=bad)]
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, sched, clk)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    open_before_frames(cm, clk, prefer(640))
    cm.poll()
    clk.t = 100.01
    cm.poll()
    t = cm.select_for_tick(None, 0.05)
    assert t["sources"]["wrist_left"]["frame"].payload == "good" and t["sources"]["wrist_left"]["seq"] == 0   # latest NOT replaced
    assert cm.report()["sources"]["wrist_left"]["invalid_driver_stamp_rejected"] == 1
    assert any(e["kind"] == "invalid_driver_stamp_rejected" for e in cm.report()["events"])


def test_missing_driver_stamp_is_poll_attributed_and_labelled():
    clk = FakeClock(100.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(100.0, 0, None, host_stamp=None)], clk)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    open_before_frames(cm, clk, prefer(640))
    cm.poll()
    t = cm.select_for_tick(None, 0.05)
    e = t["sources"]["wrist_left"]
    assert e["time_provenance"] == "poll" and "queue latency unknown" in e["age_basis"] and e["age_s"] == 0.0
    assert cm.report()["sources"]["wrist_left"]["poll_attributed_frames"] == 1


def test_invalid_selection_inputs_raise_instead_of_completing():
    clk = FakeClock(100.0)
    cm = rig(clk)
    open_before_frames(cm, clk, prefer(1280))
    cm.poll()
    with pytest.raises(ValueError):
        cm.select_for_tick(float("nan"), 0.05)
    with pytest.raises(ValueError):
        cm.select_for_tick(100.0, 0.05, max_skew_s=float("nan"))
    with pytest.raises(ValueError):
        cm.select_for_tick(100.0, float("inf"))
    clk.t = float("nan")
    with pytest.raises(RuntimeError):
        cm.select_for_tick(None, 0.05)
    clk.t = 100.03
    cm.poll()
    assert cm.select_for_tick(None, 0.05)["complete"]           # a valid call afterwards still works; baselines untouched


# ----------------------------------------------------------------------------- FR12-02: session lifecycle
def test_close_revokes_selection_and_reopen_accepts_seq_zero_never_old_frames():
    clk = FakeClock(100.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(100.0, 10, None, payload="old-session")], clk)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    open_before_frames(cm, clk, prefer(640))
    cm.poll()
    assert cm.select_for_tick(None, 0.05)["sources"]["wrist_left"]["frame"].payload == "old-session"
    assert cm.close_all() == {} and not cm.opened and not src.is_open
    with pytest.raises(RuntimeError):
        cm.select_for_tick(None, 0.05)
    with pytest.raises(RuntimeError):
        cm.poll()
    src.extend([ScheduledFrame(100.02, 0, None, payload="new-session")])
    cm.open_all(prefer(640))
    clk.t = 100.03
    cm.poll()
    t = cm.select_for_tick(None, 0.05)
    assert t["sources"]["wrist_left"]["frame"].payload == "new-session" and t["sources"]["wrist_left"]["seq"] == 0 and t["session_id"] == 2
    rep = cm.report()["sources"]["wrist_left"]
    assert rep["duplicates_or_out_of_order_rejected"] == 0 and rep["frames"] == 2


def test_partial_open_failure_rolls_back_and_reports_unclosed():
    clk = FakeClock(100.0)
    left = FakeFrameSource("L", "wrist_left", WRIST_MODES, [], clk)
    right = FakeFrameSource("R", "wrist_right", WRIST_MODES, [], clk, fail_open=OSError("busy"))
    cm = CaptureManager([left, right], {"wrist_left": ["wrist_left"], "wrist_right": ["wrist_right"]}, clock=clk)
    with pytest.raises(RuntimeError):
        cm.open_all(prefer(640))
    assert not cm.opened and not left.is_open and left.calls == ["enumerate", "open", "flush", "close"] and right.calls == ["enumerate", "open", "close"]
    assert cm.unclosed == {}
    cm.open_all(prefer(640))                                   # the one-shot failure is gone: a clean retry works
    assert cm.opened and left.is_open and right.is_open


def test_close_failure_stays_unclosed_and_is_retryable():
    clk = FakeClock(100.0)
    left = FakeFrameSource("L", "wrist_left", WRIST_MODES, [], clk, fail_close=OSError("stuck"))
    cm = CaptureManager([left], {"wrist_left": ["wrist_left"]}, clock=clk)
    cm.open_all(prefer(640))
    assert cm.close_all() == {"wrist_left": "OSError"} and cm.unclosed == {"wrist_left": "OSError"} and left.is_open
    with pytest.raises(RuntimeError):
        cm.open_all(prefer(640))                               # no new session over an unclosed device
    assert cm.close_all() == {} and not left.is_open and cm.unclosed == {}
    cm.open_all(prefer(640))
    assert cm.opened


def test_enumeration_or_selection_failure_opens_nothing():
    clk = FakeClock(100.0)
    left = FakeFrameSource("L", "wrist_left", WRIST_MODES, [], clk)
    right = FakeFrameSource("R", "wrist_right", [], [], clk)      # enumerates no modes
    cm = CaptureManager([left, right], {"wrist_left": ["wrist_left"], "wrist_right": ["wrist_right"]}, clock=clk)
    with pytest.raises(ValueError):
        cm.open_all(prefer(640))
    assert left.calls == ["enumerate"] and not left.is_open and not cm.opened


# ----------------------------------------------------------------------------- FR15-01: owned-clock high-water mark covers polls
def test_clock_rollback_between_poll_and_first_selection_is_refused():
    clk = FakeClock(98.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(99.0, 0, None)], clk)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    cm.open_all(prefer(640))
    clk.t = 100.0
    cm.poll()                                                   # stamp 99 received at 100: already 1 s old
    clk.t = 99.01
    with pytest.raises(RuntimeError):
        cm.select_for_tick(99.01, 0.05, max_skew_s=0.05)        # rollback below the poll's clock reading: refused, not 'fresh'
    assert cm.latest["wrist_left"].host_monotonic_s == 99.0 and cm.latest["wrist_left"].session_id == 1   # the refused call changed nothing
    clk.t = 100.0
    t = cm.select_for_tick(None, 0.05)
    assert not t["complete"] and t["sources"]["wrist_left"]["reason"].startswith("stale")   # control: at the real time the frame is stale
    src.extend([ScheduledFrame(100.01, 1, None)])
    clk.t = 100.02
    cm.poll()
    t = cm.select_for_tick(None, 0.05)
    assert t["complete"] and t["sources"]["wrist_left"]["seq"] == 1 and abs(t["sources"]["wrist_left"]["age_s"] - 0.01) < 1e-9   # forward progress recovers


def test_clock_rollback_between_two_selections_seen_only_by_a_poll_is_refused():
    clk = FakeClock(100.0)
    cm = rig(clk)
    open_before_frames(cm, clk, prefer(1280))
    cm.poll()
    cm.select_for_tick(None, 0.05)
    clk.t = 100.4
    cm.poll()                                                   # the poll advances the high-water mark
    clk.t = 100.2
    with pytest.raises(RuntimeError):
        cm.select_for_tick(None, 0.05)
    with pytest.raises(RuntimeError):
        cm.poll()                                               # a poll below the mark is refused as well


# ----------------------------------------------------------------------------- FR15-02: session attribution boundary
def test_frame_queued_in_the_old_session_is_not_relabelled_after_reopen():
    clk = FakeClock(100.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(100.0, 0, None, payload="queued-in-old-session"), ScheduledFrame(100.02, 0, None, payload="new")], clk, has_flush=False)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    cm.open_all(prefer(640))
    cm.close_all()                                              # the old frame is still in the driver queue
    clk.t = 100.01
    cm.open_all(prefer(640))
    clk.t = 100.03
    cm.poll()
    t = cm.select_for_tick(None, 0.05)
    assert t["sources"]["wrist_left"]["frame"].payload == "new" and t["complete"]
    assert cm.report()["sources"]["wrist_left"]["pre_session_stamp_rejected"] == 1


def test_source_with_flush_drops_the_old_queue_at_open():
    clk = FakeClock(100.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(100.0, 5, None, host_stamp=None, payload="old")], clk)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    cm.open_all(prefer(640))
    cm.close_all()
    clk.t = 100.01
    cm.open_all(prefer(640))
    assert "flush" in src.calls
    cm.poll()
    t = cm.select_for_tick(None, 0.05)
    assert t["sources"]["wrist_left"]["frame"] is None             # the queued old frame was discarded by the flush, nothing published


def test_unstamped_frames_without_a_flush_contract_never_complete_a_selection():
    clk = FakeClock(100.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(100.0, 0, None, host_stamp=None)], clk, has_flush=False)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    cm.open_all(prefer(640))
    cm.poll()
    t = cm.select_for_tick(None, 0.05)
    e = t["sources"]["wrist_left"]
    assert e["frame"] is not None and e["queue_isolation"] == "unverified" and not t["complete"] and "unverified_queue_attribution" in e["reason"]
    assert cm.report()["sources"]["wrist_left"]["unverified_queue_frames"] == 1 and any(ev["kind"] == "queue_isolation_unverified" for ev in cm.report()["events"])


def test_in_flight_read_across_close_and_reopen_is_discarded():
    clk = FakeClock(100.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(100.0, 0, None, payload="old-read")], clk)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    open_before_frames(cm, clk, prefer(640))

    def boundary():
        cm.close_all()
        clk.t = 100.01
        cm.open_all(prefer(640))

    src.read_hook = boundary
    out = cm.poll()                                             # this poll's read started in session 1 and returned in session 2
    assert out["wrist_left"] is None and cm.latest["wrist_left"] is None
    assert cm.report()["sources"]["wrist_left"]["cross_session_read_discarded"] == 1
    t = cm.select_for_tick(None, 0.05)
    assert not t["complete"] and t["session_id"] == 2
    src.extend([ScheduledFrame(100.02, 0, None, payload="new")])
    clk.t = 100.03
    cm.poll()
    assert cm.select_for_tick(None, 0.05)["sources"]["wrist_left"]["frame"].payload == "new"   # the new session recovers


def test_close_only_mid_stream_in_a_multi_source_rig_discards_the_outstanding_read():
    clk = FakeClock(100.0)
    cm = rig(clk)
    open_before_frames(cm, clk, prefer(1280))
    cm.sources["zed_right"].read_hook = lambda: cm.close_all()
    out = cm.poll()
    assert out["zed_right"] is None and not cm.opened
    with pytest.raises(RuntimeError):
        cm.select_for_tick(None, 0.05)


# ----------------------------------------------------------------------------- FR18-01: equal-timestamp causality at the reopen boundary
# The clock does NOT advance in these cases: equal readings are legal for a non-decreasing clock, so causality (what was
# queued before the flush / before the open) must decide, never the timestamp value.
def test_no_flush_stamped_frame_equal_to_the_open_time_is_not_attributed_to_the_new_session():
    clk = FakeClock(100.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(100.0, 0, None, payload="queued-before-close-at-same-time")], clk, has_flush=False)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    cm.open_all(prefer(640))
    cm.close_all()
    cm.open_all(prefer(640))                                    # same instant: session 2 opens at 100.0, the old frame is stamped 100.0
    out = cm.poll()
    assert out["wrist_left"] is None and cm.latest["wrist_left"] is None
    t = cm.select_for_tick(100.0, 0.05, max_skew_s=0.05)
    assert not t["complete"] and t["sources"]["wrist_left"]["reason"] == "no_frame_received_in_this_session"
    rep = cm.report()["sources"]["wrist_left"]
    assert rep["pre_session_stamp_rejected"] == 1 and rep["frames"] == 0
    assert any(e["kind"] == "pre_session_stamp_rejected" and e.get("flushed") is False for e in cm.report()["events"])


@pytest.mark.parametrize("stamp", ["auto", None], ids=["driver_stamped", "unstamped"])
def test_fake_source_flush_discards_a_frame_queued_at_the_very_instant_of_the_reopen(stamp):
    clk = FakeClock(99.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(100.0, 0, 100.0, payload="queued-in-old-session", host_stamp=stamp)], clk)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    cm.open_all(prefer(640))                                    # session 1 at 99.0
    clk.t = 100.0                                               # the frame is now readable but NOT read
    cm.close_all()
    cm.open_all(prefer(640))                                    # session 2 at the SAME instant: flush must take the queued frame
    out = cm.poll()
    assert out["wrist_left"] is None and cm.latest["wrist_left"] is None
    t = cm.select_for_tick(100.0, 0.05, max_skew_s=0.05)
    assert not t["complete"] and t["session_id"] == 2
    rep = cm.report()["sources"]["wrist_left"]
    assert rep["frames"] == 0 and rep["unverified_queue_frames"] == 0 and src.calls.count("flush") == 2
    # positive control at the SAME clock value: a frame appended after the flush is causally new and is selected
    src.extend([ScheduledFrame(100.0, 0, 100.0, payload="new", host_stamp=stamp)])
    cm.poll()
    t = cm.select_for_tick(100.0, 0.05, max_skew_s=0.05)
    e = t["sources"]["wrist_left"]
    assert t["complete"] and e["frame"].payload == "new" and e["frame"].session_id == 2 and e["queue_isolation"] == "verified" and e["age_s"] == 0.0


def test_fake_source_flush_boundary_semantics_below_equal_above():
    clk = FakeClock(100.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(99.99, 0, None, payload="below"), ScheduledFrame(100.0, 1, None, payload="equal"), ScheduledFrame(100.01, 2, None, payload="above")], clk)
    src.enumerate_modes()
    src.open(WRIST_MODES[0])
    src.flush()                                                 # at 100.0: 'below' and 'equal' were already queued -> gone; 'above' is not yet available
    assert src.read() is None
    clk.t = 100.01
    fr = src.read()
    assert fr is not None and fr.payload == "above" and fr.seq == 2
    assert src.read() is None


def test_fake_source_older_frame_control_is_still_flushed_and_no_flush_unstamped_stays_unverified():
    clk = FakeClock(99.0)
    src = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [ScheduledFrame(99.99, 0, None, host_stamp=None, payload="older")], clk)
    cm = CaptureManager([src], {"wrist_left": ["wrist_left"]}, clock=clk)
    cm.open_all(prefer(640))
    clk.t = 100.0
    cm.close_all()
    cm.open_all(prefer(640))
    cm.poll()
    assert not cm.select_for_tick(100.0, 0.05, max_skew_s=0.05)["complete"]          # the reviewer's 99.99 control still fails closed
    clk2 = FakeClock(100.0)
    src2 = FakeFrameSource("dev", "wrist_left", WRIST_MODES, [], clk2, has_flush=False)
    cm2 = CaptureManager([src2], {"wrist_left": ["wrist_left"]}, clock=clk2)
    cm2.open_all(prefer(640))
    src2.extend([ScheduledFrame(100.0, 0, None, host_stamp=None, payload="diag")])  # appended after open, no stamp, no flush contract
    cm2.poll()
    t = cm2.select_for_tick(None, 0.05)
    e = t["sources"]["wrist_left"]
    assert e["frame"] is not None and e["queue_isolation"] == "unverified" and not t["complete"]  # visible for diagnostics, never a complete tick
