"""Synthetic capture -> dataset rehearsal: CaptureManager bundles into EpisodeRecorder, traced row by row (M3). Fake sources only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nexarm_transfer.bundle_recorder import REJECTIONS_REL_PATH, TRACE_REL_PATH, EpisodeRecorder, row_sha256, verify_capture_trace
from nexarm_transfer.capture import CaptureManager, FakeFrameSource, regular_schedule
from nexarm_transfer.dataset_check import ExpectedSchema, check_dataset
from nexarm_transfer.fake_bus import FakeClock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "m3_dataset_check.py"
ZED_MODES = [{"width": 1280, "height": 720, "fps": 30, "pixel_format": "BGRA"}]
WRIST_MODES = [{"width": 640, "height": 480, "fps": 30, "pixel_format": "MJPG"}]
GROUPS = {"zed": ["zed_left", "zed_right"], "wrist_left": ["wrist_left"], "wrist_right": ["wrist_right"]}
ROLES = ("zed_left", "zed_right", "wrist_left", "wrist_right")
CAM_KEYS = {"zed_left": "observation.images.zed_left", "wrist_left": "observation.images.wrist_left", "wrist_right": "observation.images.wrist_right"}
FPS = 20


def first(role, modes):
    return modes[0]


def rig(clk, start, n=400, stall=None):
    """Four fake cameras at 20 fps; `stall` = {role: (from_s, to_s)} drops that role's frames in the window (a stalled camera)."""
    def sched(offset, dev):
        s = regular_schedule(start_s=start + offset, fps=FPS, n=n, device_offset_s=dev)
        return s

    srcs = [FakeFrameSource("ZED-SN-0001-L", "zed_left", ZED_MODES, sched(0.0, 5.0), clk), FakeFrameSource("ZED-SN-0001-R", "zed_right", ZED_MODES, sched(0.0, 5.0), clk),
            FakeFrameSource("usb-1.2:wrist", "wrist_left", WRIST_MODES, sched(0.004, 0.0), clk), FakeFrameSource("usb-1.3:wrist", "wrist_right", WRIST_MODES, sched(0.011, 0.0), clk)]
    if stall:
        for s in srcs:
            if s.role in stall:
                a, b = stall[s.role]
                s._schedule = [f for f in s._schedule if not (a <= f.available_at_s < b)]
    return CaptureManager(srcs, GROUPS, clock=clk, wall_clock=lambda: 1.7e9 + clk())


def run_rehearsal(root, episodes=((100.0, 30), (200.0, 25)), stall=None, train=(0,), fps=FPS, max_age=0.06):
    """ONE CaptureManager for the whole rehearsal (session ids are unique per manager), one session per episode
    (close_all / open_all in between); ticks every 1/fps, 20 ms after the nominal frame time."""
    rng = np.random.default_rng(0)
    rec = EpisodeRecorder(root, fps, CAM_KEYS, ROLES, max_age)
    log = []
    clk = FakeClock(episodes[0][0] - 0.01)
    cm = rig(clk, episodes[0][0], stall=stall)
    for k, (start, n_ticks) in enumerate(episodes):
        clk.t = start - 0.01
        if k > 0:
            for role, src in cm.sources.items():
                off, dev = {"zed_left": (0.0, 5.0), "zed_right": (0.0, 5.0), "wrist_left": (0.004, 0.0), "wrist_right": (0.011, 0.0)}[role]
                src.extend(regular_schedule(start_s=start + off, fps=fps, n=400, device_offset_s=dev))
        cm.open_all(first)
        rec.start_episode()
        base = rng.uniform(1000, 3000, size=12)
        for i in range(n_ticks):
            clk.t = start + i / fps + 0.02
            cm.poll()
            b = cm.select_for_tick(clk.t - 0.005, max_age, max_skew_s=0.05)
            st = base + rng.normal(0, 5, 12) + i
            ok, why = rec.record_tick(b, st, st + rng.normal(0, 10, 12), clk.t - 0.005)
            log.append((start, i, b["complete"], ok, why))
        rec.end_episode()
        cm.close_all()
    rec.finalize(list(train))
    return rec, log


def test_clean_rehearsal_writes_a_traced_dataset_that_passes_every_check(tmp_path):
    ds = tmp_path / "ds"
    rec, log = run_rehearsal(ds)
    assert all(ok for *_, ok, _ in log) and sum(1 for *_, ok, _ in log if ok) == 55
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.passed, r.failures
    assert r.metrics["capture_trace"] == "present" and all(r.checks[k] for k in r.checks if k.startswith("capture_trace_"))
    assert r.metrics["stats_provenance"].startswith("declared_train_subset_recomputed_consistent") and r.metrics["capture_trace_rejections"] == {"episodes": 2, "rejected_ticks": 0, "accepted_rows": 55}
    info = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["nexarm_rehearsal"]["images_stored"] is False and info["splits"] == {"train": "0:1", "val": "1:2"}
    sess = json.loads((ds / "meta" / "nexarm_splits.json").read_text(encoding="utf-8"))["sessions"]
    assert sess == {"0": "capture_session_1", "1": "capture_session_2"}       # one manager, one capture session per episode
    tr = pq.read_table(ds / TRACE_REL_PATH).to_pydict()
    cams = json.loads(tr["cameras_json"][0])
    assert set(cams) == set(ROLES) and cams["zed_left"]["identity"] == "ZED-SN-0001-L" and cams["wrist_right"]["time_provenance"] == "driver" and cams["wrist_right"]["queue_isolation"] == "verified"
    assert 0.0 < cams["zed_left"]["age_s"] <= 0.06 and tr["tick_now_s"][0] == pytest.approx(100.02)
    d = pq.read_table(ds / "data" / "chunk-000" / "file-000.parquet").to_pydict()
    assert row_sha256(d["observation.state"][7], d["action"][7]) == tr["row_sha256"][7]


def test_stalled_camera_ticks_are_rejected_and_never_become_rows(tmp_path):
    ds = tmp_path / "ds"
    rec, log = run_rehearsal(ds, episodes=((100.0, 40),), stall={"wrist_left": (100.5, 100.9)}, train=(0,))
    rejected = [l for l in log if not l[3]]
    assert 6 <= len(rejected) <= 9 and all(not l[2] for l in rejected) and all(any(w.startswith("bundle_incomplete") for w in l[4]) and any("wrist_left" in w for w in l[4]) for l in rejected)
    led = json.loads((ds / REJECTIONS_REL_PATH).read_text(encoding="utf-8"))["0"]
    assert led["offered"] == 40 and led["accepted"] == 40 - len(rejected) and len(led["rejected"]) == len(rejected) and "wrist_left" in json.dumps(led["rejected"][0]["reasons"])
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.passed, r.failures                       # rows are still contiguous at fps spacing: the recorder drops the TICK, it does not stretch time
    assert r.metrics["capture_trace_rejections"]["rejected_ticks"] == len(rejected) and r.metrics["episodes"]["n"] == 1
    tr = pq.read_table(ds / TRACE_REL_PATH).to_pydict()
    gaps = np.diff(np.asarray(tr["tick_now_s"]))
    assert gaps.max() > 0.3 and (gaps > 0).all()      # the stall is visible in the trace as a jump in owned-clock time, not hidden in the row timestamps


def test_incomplete_bundle_and_bad_inputs_are_rejected_with_reasons(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ds", FPS, CAM_KEYS, ROLES, 0.06)
    rec.start_episode()
    ok, why = rec.record_tick({"complete": False, "sources": {}, "session_id": 1, "now_s": 1.0}, np.zeros(12), np.zeros(12))
    assert not ok and "bundle_incomplete" in why and any(w.startswith("missing_frame:zed_left") for w in why)
    ok, why = rec.record_tick("not a bundle", np.zeros(12), np.zeros(12))
    assert not ok and "bundle_not_a_dict" in why
    clk = FakeClock(99.99)
    cm = rig(clk, 100.0)
    cm.open_all(first)
    clk.t = 100.02
    cm.poll()
    b = cm.select_for_tick(None, 0.06)
    assert b["complete"]
    ok, why = rec.record_tick(b, np.full(12, np.nan), np.zeros(12))
    assert not ok and why == ["state_invalid"]
    ok, why = rec.record_tick(b, np.zeros(6), np.zeros(12))
    assert not ok and why == ["state_invalid"]
    ok, why = rec.record_tick(b, np.zeros(12), np.zeros(12), float("inf"))
    assert not ok and why == ["state_sample_time_invalid"]
    ok, why = rec.record_tick(b, np.zeros(12), np.zeros(12), 100.0)
    assert ok
    ok, why = rec.record_tick(b, np.zeros(12), np.zeros(12))          # same bundle again: the owned clock did not advance
    assert not ok and why[0].startswith("tick_time_not_advancing")
    forged = dict(b, session_id=2)
    clk.t = 100.07
    cm.poll()
    b2 = cm.select_for_tick(None, 0.06)
    ok, why = rec.record_tick(dict(b2, session_id=2), np.zeros(12), np.zeros(12))
    assert not ok and why == ["session_changed_mid_episode:1->2"]
    assert rec.rejections["0"]["offered"] == 8 and rec.rejections["0"]["accepted"] == 1 and len(rec.rejections["0"]["rejected"]) == 7
    assert forged["session_id"] == 2


def test_episode_with_no_accepted_rows_is_not_written(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ds", FPS, CAM_KEYS, ROLES, 0.06)
    rec.start_episode()
    rec.record_tick({"complete": False}, np.zeros(12), np.zeros(12))
    with pytest.raises(RuntimeError):
        rec.end_episode()


# ----------------------------------------------------------------------------- trace verification negative controls (fail-closed)
def _run_cli(ds):
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(ds), "--fps", str(FPS)], capture_output=True, text=True, encoding="utf-8", timeout=120)
    return r.returncode, json.loads(r.stdout.strip().splitlines()[-1])


def _rewrite_trace(ds, edit):
    p = ds / TRACE_REL_PATH
    t = pq.read_table(p)
    d = t.to_pydict()
    edit(d)
    pq.write_table(pa.table(d, schema=t.schema), p)


def test_tampered_data_row_breaks_the_row_hash(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds)
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    d = pq.read_table(f0).to_pydict()
    d["action"][3] = [v + 1.0 for v in d["action"][3]]
    pq.write_table(pa.table(d), f0)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_row_hash_matches" in r.failures and r.metrics["capture_trace_row_hash_mismatches"] == [(0, 3, 3)]
    assert "stats_record_data_files_bound" in r.failures                 # the stats record catches the same tamper by sha256
    code, out = _run_cli(ds)
    assert code == 1 and "capture_trace_row_hash_matches" in out["failures"]


def test_trace_row_removed_or_added_breaks_one_to_one(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds)

    def drop_last(d):
        for k in d:
            d[k] = d[k][:-1]
    _rewrite_trace(ds, drop_last)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_rows_one_to_one" in r.failures and r.metrics["capture_trace_rows"]["data_only"] == 1 and "capture_trace_rejections_accounted" in r.failures
    run_rehearsal(ds)

    def add_phantom(d):
        for k in d:
            d[k] = d[k] + [d[k][-1]]
        d["frame_index"][-1] = 999
        d["index"][-1] = 999
    _rewrite_trace(ds, add_phantom)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_rows_one_to_one" in r.failures and r.metrics["capture_trace_rows"]["trace_only"] == 1


def test_phantom_data_row_without_trace_breaks_one_to_one(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 30),), train=(0,))
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    d = pq.read_table(f0).to_pydict()
    for k in d:
        d[k] = d[k] + [d[k][-1]]
    d["frame_index"][-1] = 30
    d["index"][-1] = 30
    d["timestamp"][-1] = 30 / FPS
    pq.write_table(pa.table(d), f0)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_rows_one_to_one" in r.failures and r.metrics["capture_trace_rows"]["data_only"] == 1


def test_trace_marked_incomplete_or_stale_or_unverified_fails(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds)

    def mark_incomplete(d):
        d["complete"][5] = False
    _rewrite_trace(ds, mark_incomplete)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_all_complete" in r.failures

    def stale_camera(d):
        c = json.loads(d["cameras_json"][5])
        c["wrist_left"]["age_s"] = 0.5
        d["cameras_json"][5] = json.dumps(c, sort_keys=True)
    run_rehearsal(ds)
    _rewrite_trace(ds, stale_camera)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_cameras_recorded" in r.failures and any("wrist_left:age_out_of_range" in p for p in r.metrics["capture_trace_camera_problems"])

    def unverified(d):
        c = json.loads(d["cameras_json"][2])
        c["zed_right"]["queue_isolation"] = "unverified"
        d["cameras_json"][2] = json.dumps(c, sort_keys=True)
    run_rehearsal(ds)
    _rewrite_trace(ds, unverified)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_cameras_recorded" in r.failures and any("zed_right:queue_isolation" in p for p in r.metrics["capture_trace_camera_problems"])

    def drop_role(d):
        c = json.loads(d["cameras_json"][0])
        del c["zed_left"]
        d["cameras_json"][0] = json.dumps(c, sort_keys=True)
    run_rehearsal(ds)
    _rewrite_trace(ds, drop_role)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_cameras_recorded" in r.failures and "row0:zed_left:missing" in r.metrics["capture_trace_camera_problems"]


def test_session_mismatch_with_splits_and_non_increasing_ticks_fail(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds)
    sp = ds / "meta" / "nexarm_splits.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    s["sessions"]["1"] = "capture_session_7"
    sp.write_text(json.dumps(s), encoding="utf-8")
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_session_per_episode_matches_splits" in r.failures and "stats_record_metadata_files_bound" in r.failures
    run_rehearsal(ds)

    def two_sessions(d):
        d["session_id"][3] = 9
    _rewrite_trace(ds, two_sessions)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_session_per_episode_matches_splits" in r.failures and r.metrics["capture_trace_sessions"]["0"] == [1, 9]
    run_rehearsal(ds)

    def rollback(d):
        d["tick_now_s"][4] = d["tick_now_s"][3]
    _rewrite_trace(ds, rollback)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_tick_times_increasing" in r.failures


def test_rejection_ledger_tampering_fails(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_right": (100.3, 100.5)}, train=(0,))
    p = ds / REJECTIONS_REL_PATH
    led = json.loads(p.read_text(encoding="utf-8"))
    assert led["0"]["rejected"], "fixture must reject some ticks"
    led["0"]["rejected"] = []                                  # hide the rejections: offered != accepted + rejected
    p.write_text(json.dumps(led), encoding="utf-8")
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_rejections_accounted" in r.failures
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_right": (100.3, 100.5)}, train=(0,))
    led = json.loads(p.read_text(encoding="utf-8"))
    led["0"]["offered"] += 1                                   # an offered tick that is neither a row nor a recorded rejection
    p.write_text(json.dumps(led), encoding="utf-8")
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_rejections_accounted" in r.failures
    # NOTE: a ledger rewritten to claim "nothing was rejected" (offered = accepted, rejected = []) is arithmetically consistent and
    # cannot be refuted from the ledger alone; the owned-clock gaps in the trace show the stall but are not proof of a rejection.
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_right": (100.3, 100.5)}, train=(0,))
    p.unlink()
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_rejections_accounted" in r.failures


def test_dataset_without_trace_is_layered_unchanged(tmp_path):
    from nexarm_transfer.synthetic_dataset import write_synthetic_v3_dataset
    ds = write_synthetic_v3_dataset(tmp_path / "ds")
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.passed and r.metrics["capture_trace"] == "absent" and not any(k.startswith("capture_trace_") for k in r.checks)


def test_verify_capture_trace_direct_requires_declaration(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds)
    info_p = ds / "meta" / "info.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    info["nexarm_rehearsal"]["images_stored"] = True            # a rehearsal that claims stored images without video files is refused
    info_p.write_text(json.dumps(info), encoding="utf-8")
    checks, metrics = verify_capture_trace(ds)
    assert not checks["capture_trace_declared_in_info"] and metrics["capture_trace"] == "present"
