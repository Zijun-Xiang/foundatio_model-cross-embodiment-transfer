"""Synthetic capture -> dataset rehearsal: CaptureManager bundles (synthetic image payloads) + two GuardedFollower fake-bus state
samples into EpisodeRecorder, traced row by row (M3). Fake cameras and fake buses only; no hardware."""
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nexarm_transfer.bundle_recorder import (IMAGE_CONTENT_SYNTHETIC, IMAGE_STORAGE_HF_STRUCT, REJECTIONS_REL_PATH, TRACE_REL_PATH, EpisodeRecorder, decode_synthetic_image, identity_digest8,
                                             load_png, row_sha256, synthetic_image, values_sha256, verify_capture_trace)
from nexarm_transfer.capture import CaptureManager, FakeFrameSource, regular_schedule
from nexarm_transfer.command_guard import JointLimits
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.dataset_check import ExpectedSchema, check_dataset
from nexarm_transfer.fake_bus import FakeClock, FakeFrameBus, good_frame
from nexarm_transfer.guarded_follower import GuardedFollower

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "m3_dataset_check.py"
ZED_MODES = [{"width": 1280, "height": 720, "fps": 30, "pixel_format": "BGRA"}]
WRIST_MODES = [{"width": 640, "height": 480, "fps": 30, "pixel_format": "MJPG"}]
GROUPS = {"zed": ["zed_left", "zed_right"], "wrist_left": ["wrist_left"], "wrist_right": ["wrist_right"]}
ROLES = ("zed_left", "zed_right", "wrist_left", "wrist_right")
CAM_KEYS = {"zed_left": "observation.images.zed_left", "wrist_left": "observation.images.wrist_left", "wrist_right": "observation.images.wrist_right"}
IDENT = {"zed_left": "ZED-SN-0001-L", "zed_right": "ZED-SN-0001-R", "wrist_left": "usb-1.2:wrist", "wrist_right": "usb-1.3:wrist"}
OFFSETS = {"zed_left": (0.0, 5.0), "zed_right": (0.0, 5.0), "wrist_left": (0.004, 0.0), "wrist_right": (0.011, 0.0)}
FPS = 20
SHAPE = (24, 32, 3)


def first(role, modes):
    return modes[0]


def imaged(role, schedule, bad_payload=False):
    """Give every scheduled frame a synthetic image payload encoding (identity, seq) (or a non-image payload for the negative test)."""
    return [dataclasses.replace(f, payload=("img", f.seq) if bad_payload else synthetic_image(IDENT[role], f.seq, SHAPE)) for f in schedule]


def sched(role, start, n=400):
    off, dev = OFFSETS[role]
    return regular_schedule(start_s=start + off, fps=FPS, n=n, device_offset_s=dev)


def rig(clk, start, n=400, stall=None, bad_payload_roles=()):
    """Four fake cameras at 20 fps with image payloads; `stall` = {role: (from_s, to_s)} drops that role's frames in the window."""
    srcs = []
    for role, modes in (("zed_left", ZED_MODES), ("zed_right", ZED_MODES), ("wrist_left", WRIST_MODES), ("wrist_right", WRIST_MODES)):
        s = imaged(role, sched(role, start, n), bad_payload=role in bad_payload_roles)
        if stall and role in stall:
            a, b = stall[role]
            s = [f for f in s if not (a <= f.available_at_s < b)]
        srcs.append(FakeFrameSource(IDENT[role], role, modes, s, clk))
    return CaptureManager(srcs, GROUPS, clock=clk, wall_clock=lambda: 1.7e9 + clk())


class FakeArm:
    """A GuardedFollower on a FakeFrameBus whose CMD 96 replies follow a smooth synthetic trajectory (no robot semantics)."""

    def __init__(self, clk, seed, n_reads=2000, joint_names=JOINT_NAMES):
        self.rng = np.random.default_rng(seed)
        self.pos = self.rng.uniform(1500, 2500, size=6).round().astype(int)
        self.names = tuple(joint_names)
        self.bus = FakeFrameBus([self._reply for _ in range(n_reads)])
        self.f = GuardedFollower(self.bus, self.names, [JointLimits(n) for n in self.names], clock=clk, validator_kwargs={"max_stale_s": 1.0}, guard_kwargs={"max_delta_per_tick": 100, "max_observation_age_s": 0.5})
        self.f.connect()

    def _reply(self, _bus):
        self.pos = np.clip(self.pos + self.rng.integers(-3, 4, size=6), 0, 4095)
        return good_frame(tuple(int(v) for v in self.pos))


def run_rehearsal(root, episodes=((100.0, 30), (200.0, 25)), stall=None, train=(0,), fps=FPS, max_age=0.06, use_samples=True, bad_payload_roles=(), right_names=JOINT_NAMES):
    """ONE CaptureManager and two FakeArms for the whole rehearsal; one capture session per episode (close_all / open_all
    between episodes); ticks every 1/fps, 20 ms after the nominal frame time; both arms read right after the selection."""
    rng = np.random.default_rng(0)
    rec = EpisodeRecorder(root, fps, CAM_KEYS, ROLES, max_age, image_shape=SHAPE)
    log = []
    clk = FakeClock(episodes[0][0] - 0.01)
    cm = rig(clk, episodes[0][0], stall=stall, bad_payload_roles=bad_payload_roles)
    arms = {"left": FakeArm(clk, 1), "right": FakeArm(clk, 2, joint_names=right_names)}
    for k, (start, n_ticks) in enumerate(episodes):
        clk.t = start - 0.01
        if k > 0:
            for role, src in cm.sources.items():
                src.extend(imaged(role, sched(role, start)))
        cm.open_all(first)
        rec.start_episode()
        base = rng.uniform(1000, 3000, size=12)
        for i in range(n_ticks):
            clk.t = start + i / fps + 0.02
            cm.poll()
            b = cm.select_for_tick(clk.t - 0.005, max_age, max_skew_s=0.05)
            action = base + rng.normal(0, 10, 12) + i
            if use_samples:
                samples = {a: arm.f.read_state() for a, arm in arms.items()}
                ok, why = rec.record_tick(b, action=action, state_samples=samples)
            else:
                ok, why = rec.record_tick(b, state=base + rng.normal(0, 5, 12) + i, action=action, state_sample_time_s=clk.t - 0.005)
            log.append((start, i, b["complete"], ok, why))
        rec.end_episode()
        cm.close_all()
    rec.finalize(list(train))
    return rec, log, arms


def _cli(ds):
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(ds), "--fps", str(FPS)], capture_output=True, text=True, encoding="utf-8", timeout=180)
    return r.returncode, json.loads(r.stdout.strip().splitlines()[-1])


def _rewrite_trace(ds, edit):
    p = ds / TRACE_REL_PATH
    t = pq.read_table(p)
    d = t.to_pydict()
    edit(d)
    pq.write_table(pa.table(d, schema=t.schema), p)


def _trace(ds):
    return pq.read_table(ds / TRACE_REL_PATH).to_pydict()


# ----------------------------------------------------------------------------- positive path
def test_clean_rehearsal_binds_images_state_and_cameras_to_every_row(tmp_path):
    ds = tmp_path / "ds"
    rec, log, arms = run_rehearsal(ds)
    assert all(ok for *_, ok, _ in log) and len(log) == 55
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.passed, r.failures
    tc = {k: v for k, v in r.checks.items() if k.startswith("capture_trace_")}
    assert tc and all(tc.values()) and {"capture_trace_images_bound", "capture_trace_state_provenance"} <= set(tc)
    assert r.metrics["capture_trace_images"] == {"stored": True, "storage": IMAGE_STORAGE_HF_STRUCT, "rows_checked": 55, "roles": sorted(CAM_KEYS)} and r.metrics["capture_trace_state_source"] == "guarded_follower_samples"
    assert r.metrics["capture_trace_rejections"] == {"capture_episodes": 2, "rejected_ticks": 0, "accepted_rows": 55}
    assert r.metrics["capture_trace_segments"] == {"lerobot_episodes": 2, "capture_episodes": 2, "breaks": 0}      # no stall -> one segment per capture episode
    info = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["nexarm_rehearsal"]["images_stored"] is True and info["nexarm_rehearsal"]["image_content"] == IMAGE_CONTENT_SYNTHETIC and info["features"]["observation.images.zed_left"]["dtype"] == "image"
    assert json.loads((ds / "meta" / "nexarm_splits.json").read_text(encoding="utf-8"))["sessions"] == {"0": "capture_session_1", "1": "capture_session_2"}
    tr = _trace(ds)
    d = pq.read_table(ds / "data" / "chunk-000" / "file-000.parquet").to_pydict()
    i = 7
    cams = json.loads(tr["cameras_json"][i])
    assert set(cams) == set(ROLES) and "image_path" not in cams["zed_right"]                        # traced but not stored (no feature key)
    rel = cams["wrist_left"]["image_path"]
    cell = d["observation.images.wrist_left"][i]
    assert cell["path"] == rel and rel == "images/observation.images.wrist_left/capture_000000/row_000007.png" and cell["bytes"] == (ds / rel).read_bytes()   # HF Image struct = file bytes
    img = load_png(ds / rel)
    assert img.shape == SHAPE and decode_synthetic_image(img) == (cams["wrist_left"]["seq"], identity_digest8("usb-1.2:wrist"))
    assert row_sha256(d["observation.state"][i], d["action"][i]) == tr["row_sha256"][i]
    sj = json.loads(tr["state_json"][i])
    assert sj["source"] == "guarded_follower_samples" and sj["values_sha256"] == values_sha256(d["observation.state"][i])
    assert sj["arms"]["left"]["issuer"] == arms["left"].f.validator.issuer and sj["arms"]["left"]["seq"] == i + 1 and sj["arms"]["right"]["t"] == pytest.approx(tr["tick_now_s"][i])
    assert len(list((ds / "images").rglob("*.png"))) == 55 * 3
    code, out = _cli(ds)
    assert code == 0 and out["passed"]


def test_synthetic_vector_state_path_still_passes(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 20),), use_samples=False)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.passed, r.failures
    assert r.metrics["capture_trace_state_source"] == "synthetic_vector" and json.loads(_trace(ds)["state_json"][0]) == {"source": "synthetic_vector", "values_sha256": json.loads(_trace(ds)["state_json"][0])["values_sha256"]}


def test_stalled_camera_ticks_are_rejected_and_never_become_rows(tmp_path):
    ds = tmp_path / "ds"
    rec, log, _ = run_rehearsal(ds, episodes=((100.0, 40),), stall={"wrist_left": (100.5, 100.9)})
    rejected = [l for l in log if not l[3]]
    assert 6 <= len(rejected) <= 9 and all(not l[2] for l in rejected) and all("bundle_incomplete" in l[4] and any("wrist_left" in w for w in l[4]) for l in rejected)
    led = json.loads((ds / REJECTIONS_REL_PATH).read_text(encoding="utf-8"))["0"]
    assert led["offered"] == 40 and led["accepted"] == 40 - len(rejected) and len(led["rejected"]) == len(rejected)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.passed, r.failures
    gaps = np.diff(np.asarray(_trace(ds)["tick_now_s"]))
    assert gaps.max() > 0.3 and (gaps > 0).all()                 # the stall is an owned-clock gap in the trace ...
    segs = json.loads((ds / "meta" / "nexarm_segments.json").read_text(encoding="utf-8"))
    assert len(segs["segments"]) == 2 and r.metrics["episodes"]["n"] == 2 and r.metrics["capture_trace_segments"]["breaks"] == 1   # ... and a SEGMENT boundary, never a 0.05 s row step
    s1 = segs["segments"][1]
    assert s1["capture_episode"] == 0 and s1["segment_index"] == 1 and s1["gap_before_s"] > 0.3 and s1["break_reason"].startswith("gap:") and s1["capture_rows"][0] == segs["segments"][0]["capture_rows"][1]
    tr = _trace(ds)
    for le in (0, 1):
        ticks = [t for t, e in zip(tr["tick_now_s"], tr["episode_index"]) if e == le]
        frames = [f for f, e in zip(tr["frame_index"], tr["episode_index"]) if e == le]
        assert frames == list(range(len(ticks))) and max(abs((t - ticks[0]) - f / FPS) for t, f in zip(ticks, frames)) < 1e-9   # row timestamps faithful to the owned clock inside each segment
    assert json.loads((ds / "meta" / "nexarm_splits.json").read_text(encoding="utf-8"))["sessions"] == {"0": "capture_session_1", "1": "capture_session_1"}
    assert json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))["splits"] == {"train": "0:2"}       # both segments of the train capture episode are train
    assert len(list((ds / "images").rglob("*.png"))) == 3 * led["accepted"]   # no image file for a rejected tick


# ----------------------------------------------------------------------------- acceptance gate (direct)
def test_non_image_payload_is_rejected(tmp_path):
    ds = tmp_path / "ds"
    rec = EpisodeRecorder(ds, FPS, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE)
    clk = FakeClock(99.99)
    cm = rig(clk, 100.0, bad_payload_roles=("wrist_right",))
    cm.open_all(first)
    clk.t = 100.02
    cm.poll()
    b = cm.select_for_tick(None, 0.06)
    assert b["complete"]
    rec.start_episode()
    ok, why = rec.record_tick(b, state=np.zeros(12), action=np.zeros(12))
    assert not ok and why == ["image_payload_invalid:wrist_right:tuple"]
    with pytest.raises(RuntimeError):
        rec.end_episode()


def test_bundle_and_vector_faults_are_rejected_with_reasons(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ds", FPS, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE)
    rec.start_episode()
    ok, why = rec.record_tick({"complete": False, "sources": {}, "session_id": 1, "now_s": 1.0}, state=np.zeros(12), action=np.zeros(12))
    assert not ok and "bundle_incomplete" in why and any(w.startswith("missing_frame:zed_left") for w in why)
    ok, why = rec.record_tick("not a bundle", state=np.zeros(12), action=np.zeros(12))
    assert not ok and "bundle_not_a_dict" in why
    clk = FakeClock(99.99)
    cm = rig(clk, 100.0)
    cm.open_all(first)
    clk.t = 100.02
    cm.poll()
    b = cm.select_for_tick(None, 0.06)
    assert b["complete"]
    assert rec.record_tick(b, state=np.full(12, np.nan), action=np.zeros(12)) == (False, ["state_invalid"])
    assert rec.record_tick(b, state=np.zeros(6), action=np.zeros(12)) == (False, ["state_invalid"])
    assert rec.record_tick(b, state=np.zeros(12), action=np.zeros(11)) == (False, ["action_invalid"])
    assert rec.record_tick(b, state=np.zeros(12), action=np.zeros(12), state_sample_time_s=float("inf")) == (False, ["state_sample_time_invalid"])
    assert rec.record_tick(b, state=np.zeros(12), action=np.zeros(12), state_sample_time_s=100.0) == (True, [])
    ok, why = rec.record_tick(b, state=np.zeros(12), action=np.zeros(12))            # same bundle again: the owned clock did not advance
    assert not ok and why[0].startswith("tick_time_not_advancing")
    clk.t = 100.07
    cm.poll()
    b2 = cm.select_for_tick(None, 0.06)
    assert rec.record_tick(dict(b2, session_id=2), state=np.zeros(12), action=np.zeros(12)) == (False, ["session_changed_mid_episode:1->2"])
    arms = {"left": FakeArm(clk, 1), "right": FakeArm(clk, 2)}
    ok, why = rec.record_tick(b2, action=np.zeros(12), state_samples={a: arm.f.read_state() for a, arm in arms.items()})
    assert not ok and why == ["state_source_mixed:samples_after_synthetic"]           # an episode stream cannot switch state source
    assert rec.rejections["0"] == {"offered": 10, "accepted": 1, "rejected": rec.rejections["0"]["rejected"]} and len(rec.rejections["0"]["rejected"]) == 9


def test_state_sample_faults_are_rejected_with_reasons(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ds", FPS, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE, max_state_age_s=0.1)
    clk = FakeClock(99.99)
    cm = rig(clk, 100.0)
    cm.open_all(first)
    arms = {"left": FakeArm(clk, 1), "right": FakeArm(clk, 2)}
    rec.start_episode()

    def tick(t):
        clk.t = t
        cm.poll()
        return cm.select_for_tick(None, 0.06)

    b = tick(100.02)
    s = {a: arm.f.read_state() for a, arm in arms.items()}
    assert rec.record_tick(b, action=np.zeros(12), state_samples={"left": s["left"]}) == (False, ["state_samples_must_be_left_and_right"])
    assert rec.record_tick(b, action=np.zeros(12), state_samples={"left": s["left"], "right": None}) == (False, ["state_sample_not_usable:right:usable=None,all_valid=None,late=None,clock_ok=None"])
    assert rec.record_tick(b, action=np.zeros(12), state_samples=s) == (True, [])
    b = tick(100.07)
    ok, why = rec.record_tick(b, action=np.zeros(12), state_samples=s)                 # same samples again: seq did not advance
    assert not ok and sorted(why) == ["state_seq_not_advancing:left:1<=1", "state_seq_not_advancing:right:1<=1"]
    old = {a: arm.f.read_state() for a, arm in arms.items()}                            # read at 100.07 ...
    b = tick(100.32)                                                                     # ... used 0.25 s later: older than max_state_age_s
    ok, why = rec.record_tick(b, action=np.zeros(12), state_samples=old)
    assert not ok and all(w.startswith("state_sample_time_out_of_range") for w in why) and len(why) == 2
    fresh = {a: arm.f.read_state() for a, arm in arms.items()}
    assert rec.record_tick(b, action=np.zeros(12), state_samples=fresh) == (True, [])
    arms["left"].f.disconnect()
    arms["left"].f.connect()                                                             # a new follower session mid-episode
    b = tick(100.37)
    s2 = {a: arm.f.read_state() for a, arm in arms.items()}
    assert s2["left"].session != fresh["left"].session
    ok, why = rec.record_tick(b, action=np.zeros(12), state_samples=s2)
    assert not ok and why == ["state_session_changed_mid_episode:left"]
    assert rec.record_tick(b, state=np.zeros(12), action=np.zeros(12)) == (False, ["state_source_mixed:synthetic_after_samples"])


# ----------------------------------------------------------------------------- negative controls on the written artefacts (fail-closed)
def test_tampered_data_row_breaks_row_and_state_hashes(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds)
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    d = pq.read_table(f0).to_pydict()
    d["observation.state"][3] = [v + 1.0 for v in d["observation.state"][3]]
    pq.write_table(pa.table(d, schema=pq.read_schema(f0)), f0)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert {"capture_trace_row_hash_matches", "capture_trace_state_provenance", "stats_record_data_files_bound"} <= set(r.failures)
    assert r.metrics["capture_trace_row_hash_mismatches"] == [(0, 3, 3)] and "row3:values_sha256_mismatch" in r.metrics["capture_trace_state_problems"]
    assert any(p.startswith("row3:left:joint_value_mismatch") for p in r.metrics["capture_trace_state_problems"])   # the per-joint mapping check sees the same tamper
    code, out = _cli(ds)
    assert code == 1 and "capture_trace_row_hash_matches" in out["failures"]


def test_image_tamper_swap_missing_and_column_mismatch_fail(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 12),))
    tr = _trace(ds)
    p5 = ds / json.loads(tr["cameras_json"][5])["zed_left"]["image_path"]
    p6 = ds / json.loads(tr["cameras_json"][6])["zed_left"]["image_path"]
    img = load_png(p5).copy()
    img[5, 5, 0] ^= 0xFF                                            # one pixel outside the code row
    from nexarm_transfer.bundle_recorder import png_bytes
    p5.write_bytes(png_bytes(img))
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_images_bound" in r.failures and any(p.startswith("row5:zed_left:sha256_mismatch") for p in r.metrics["capture_trace_image_problems"])
    run_rehearsal(ds, episodes=((100.0, 12),))
    b5, b6 = p5.read_bytes(), p6.read_bytes()
    p5.write_bytes(b6)
    p6.write_bytes(b5)                                              # swapped frames: hashes AND the encoded seq disagree with the trace
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    probs = r.metrics["capture_trace_image_problems"]
    assert "capture_trace_images_bound" in r.failures and any("row5:zed_left:sha256_mismatch" in p for p in probs) and any("row5:zed_left:image_code_mismatch:seq=6,trace_seq=5" in p for p in probs)
    run_rehearsal(ds, episodes=((100.0, 12),))
    p5.unlink()
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_images_bound" in r.failures and any(p.startswith("row5:zed_left:file_missing") for p in r.metrics["capture_trace_image_problems"])
    run_rehearsal(ds, episodes=((100.0, 12),))
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    d = pq.read_table(f0).to_pydict()
    d["observation.images.wrist_right"][2], d["observation.images.wrist_right"][3] = d["observation.images.wrist_right"][3], d["observation.images.wrist_right"][2]
    pq.write_table(pa.table(d, schema=pq.read_schema(f0)), f0)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_images_bound" in r.failures and any(p.startswith("row2:wrist_right:data_column_path_mismatch") for p in r.metrics["capture_trace_image_problems"])
    code, out = _cli(ds)
    assert code == 1 and "capture_trace_images_bound" in out["failures"]


def test_images_declared_false_while_columns_present_fails(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 6),))
    ip = ds / "meta" / "info.json"
    info = json.loads(ip.read_text(encoding="utf-8"))
    info["nexarm_rehearsal"]["images_stored"] = False
    ip.write_text(json.dumps(info), encoding="utf-8")
    checks, metrics = verify_capture_trace(ds)
    assert not checks["capture_trace_images_bound"] and any(p.startswith("images_not_declared_but_columns_present") for p in metrics["capture_trace_image_problems"])
    info["nexarm_rehearsal"]["state_source"] = "unknown"
    ip.write_text(json.dumps(info), encoding="utf-8")
    checks, _ = verify_capture_trace(ds)
    assert not checks["capture_trace_declared_in_info"]


def test_trace_rows_removed_added_or_phantom_data_break_one_to_one(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 12),))

    def drop_last(d):
        for k in d:
            d[k] = d[k][:-1]
    _rewrite_trace(ds, drop_last)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_rows_one_to_one" in r.failures and r.metrics["capture_trace_rows"]["data_only"] == 1 and "capture_trace_rejections_accounted" in r.failures
    run_rehearsal(ds, episodes=((100.0, 12),))

    def add_phantom(d):
        for k in d:
            d[k] = d[k] + [d[k][-1]]
        d["frame_index"][-1] = 999
        d["index"][-1] = 999
    _rewrite_trace(ds, add_phantom)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_rows_one_to_one" in r.failures and r.metrics["capture_trace_rows"]["trace_only"] == 1
    run_rehearsal(ds, episodes=((100.0, 12),))
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    d = pq.read_table(f0).to_pydict()
    for k in d:
        d[k] = d[k] + [d[k][-1]]
    d["frame_index"][-1], d["index"][-1], d["timestamp"][-1] = 12, 12, 12 / FPS
    pq.write_table(pa.table(d, schema=pq.read_schema(f0)), f0)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_rows_one_to_one" in r.failures and r.metrics["capture_trace_rows"]["data_only"] == 1


def test_trace_camera_and_completeness_edits_fail(tmp_path):
    ds = tmp_path / "ds"
    cases = {
        "incomplete": (lambda d: d["complete"].__setitem__(5, False), "capture_trace_all_complete", None),
        "stale": (lambda d: _edit_cam(d, 5, "wrist_left", "age_s", 0.5), "capture_trace_cameras_recorded", "wrist_left:age_out_of_range"),
        "unverified": (lambda d: _edit_cam(d, 2, "zed_right", "queue_isolation", "unverified"), "capture_trace_cameras_recorded", "zed_right:queue_isolation"),
        "missing_role": (lambda d: _edit_cam(d, 0, "zed_left", None, None), "capture_trace_cameras_recorded", "row0:zed_left:missing"),
        "image_path_dropped": (lambda d: _edit_cam(d, 1, "wrist_right", "image_path", None), "capture_trace_images_bound", "row1:wrist_right:trace_image_path_missing"),
        "trace_seq_edited": (lambda d: _edit_cam(d, 4, "zed_left", "seq", 999), "capture_trace_images_bound", "row4:zed_left:image_code_mismatch"),
    }
    for name, (edit, check, token) in cases.items():
        run_rehearsal(ds, episodes=((100.0, 10),))
        _rewrite_trace(ds, edit)
        r = check_dataset(ds, ExpectedSchema(fps=FPS))
        assert check in r.failures, (name, r.failures)
        if token:
            probs = r.metrics["capture_trace_camera_problems"] + r.metrics["capture_trace_image_problems"]
            assert any(token in p for p in probs), (name, probs)


def _edit_cam(d, i, role, field, value):
    c = json.loads(d["cameras_json"][i])
    if field is None:
        del c[role]
    elif value is None:
        c[role].pop(field, None)
    else:
        c[role][field] = value
    d["cameras_json"][i] = json.dumps(c, sort_keys=True)


def test_state_provenance_edits_fail(tmp_path):
    ds = tmp_path / "ds"

    def edit_state(i, fn):
        def _e(d):
            s = json.loads(d["state_json"][i])
            fn(s)
            d["state_json"][i] = json.dumps(s, sort_keys=True)
        return _e

    cases = {
        "arm_missing": (edit_state(3, lambda s: s["arms"].pop("right")), "row3:arms_missing"),
        "other_session": (edit_state(4, lambda s: s["arms"]["left"].__setitem__("session", "other")), "episode0:left:multiple_state_sessions"),
        "seq_backwards": (edit_state(5, lambda s: s["arms"]["right"].__setitem__("seq", 1)), "row5:right:seq_not_increasing"),
        "sample_too_old": (edit_state(6, lambda s: s["arms"]["left"].__setitem__("t", 90.0)), "row6:left:sample_time_out_of_range"),
        "sample_in_future": (edit_state(6, lambda s: s["arms"]["left"].__setitem__("t", 1e6)), "row6:left:sample_time_out_of_range"),
        "source_relabelled": (edit_state(2, lambda s: s.__setitem__("source", "synthetic_vector")), "row2:source_mismatch"),
        "values_hash": (edit_state(1, lambda s: s.__setitem__("values_sha256", "0" * 64)), "row1:values_sha256_mismatch"),
    }
    for name, (edit, token) in cases.items():
        run_rehearsal(ds, episodes=((100.0, 10),))
        _rewrite_trace(ds, edit)
        r = check_dataset(ds, ExpectedSchema(fps=FPS))
        assert "capture_trace_state_provenance" in r.failures and any(token in p for p in r.metrics["capture_trace_state_problems"]), (name, r.metrics["capture_trace_state_problems"])


def test_session_mismatch_tick_rollback_and_ledger_tampering_fail(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds)
    sp = ds / "meta" / "nexarm_splits.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    s["sessions"]["1"] = "capture_session_7"
    sp.write_text(json.dumps(s), encoding="utf-8")
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_session_per_episode_matches_splits" in r.failures and "stats_record_metadata_files_bound" in r.failures
    run_rehearsal(ds)
    _rewrite_trace(ds, lambda d: d["session_id"].__setitem__(3, 9))
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_session_per_episode_matches_splits" in r.failures and r.metrics["capture_trace_sessions"]["0"] == [1, 9]
    run_rehearsal(ds)
    _rewrite_trace(ds, lambda d: d["tick_now_s"].__setitem__(4, d["tick_now_s"][3]))
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_tick_times_increasing" in r.failures
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_right": (100.3, 100.5)})
    p = ds / REJECTIONS_REL_PATH
    led = json.loads(p.read_text(encoding="utf-8"))
    assert led["0"]["rejected"], "fixture must reject some ticks"
    led["0"]["rejected"] = []                                       # hide the rejections: offered != accepted + rejected
    p.write_text(json.dumps(led), encoding="utf-8")
    assert "capture_trace_rejections_accounted" in check_dataset(ds, ExpectedSchema(fps=FPS)).failures
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_right": (100.3, 100.5)})
    led = json.loads(p.read_text(encoding="utf-8"))
    led["0"]["offered"] += 1                                        # an offered tick that is neither a row nor a recorded rejection
    p.write_text(json.dumps(led), encoding="utf-8")
    assert "capture_trace_rejections_accounted" in check_dataset(ds, ExpectedSchema(fps=FPS)).failures
    # NOTE: a ledger rewritten to offered = accepted with an empty rejected list is arithmetically consistent and cannot be refuted
    # from the dataset alone; the owned-clock gaps in the trace show the stall but are not proof of a rejection.
    p.unlink()
    assert "capture_trace_rejections_accounted" in check_dataset(ds, ExpectedSchema(fps=FPS)).failures


def test_dataset_without_trace_is_layered_unchanged(tmp_path):
    from nexarm_transfer.synthetic_dataset import write_synthetic_v3_dataset
    ds = write_synthetic_v3_dataset(tmp_path / "ds")
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.passed and r.metrics["capture_trace"] == "absent" and not any(k.startswith("capture_trace_") for k in r.checks)


def test_synthetic_image_code_roundtrip():
    img = synthetic_image("ZED-SN-0001-L", 123456, SHAPE)
    assert img.shape == SHAPE and img.dtype == np.uint8 and decode_synthetic_image(img) == (123456, identity_digest8("ZED-SN-0001-L"))
    assert not np.array_equal(synthetic_image("a", 1), synthetic_image("b", 1)) and not np.array_equal(synthetic_image("a", 1), synthetic_image("a", 2))


# ----------------------------------------------------------------------------- FR23-01 / FR23-02 (supervisor round 23)
def test_declared_trace_or_ledger_missing_or_unreadable_fails_but_legacy_without_declaration_passes(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 12),))
    (ds / TRACE_REL_PATH).unlink()                                  # info still declares nexarm_rehearsal.trace
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert not r.passed and {"capture_trace_declared_files_present", "capture_trace_readable"} <= set(r.failures)
    assert r.metrics["capture_trace"] == "declared_but_missing" and r.metrics["capture_trace_declared_files"]["trace_present"] is False
    code, out = _cli(ds)
    assert code == 1 and "capture_trace_declared_files_present" in out["failures"]
    run_rehearsal(ds, episodes=((100.0, 12),))
    (ds / TRACE_REL_PATH).write_bytes(b"not a parquet file")
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_readable" in r.failures and "capture_trace_error" in r.metrics
    run_rehearsal(ds, episodes=((100.0, 12),))
    (ds / REJECTIONS_REL_PATH).unlink()
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert {"capture_trace_declared_files_present", "capture_trace_rejections_accounted"} <= set(r.failures)
    # legacy control: a dataset that never declared a rehearsal and has no trace stays unaffected
    from nexarm_transfer.synthetic_dataset import write_synthetic_v3_dataset
    legacy = write_synthetic_v3_dataset(tmp_path / "legacy")
    r = check_dataset(legacy, ExpectedSchema(fps=20))
    assert r.passed and r.metrics["capture_trace"] == "absent"


def test_trace_files_are_bound_by_the_stats_record(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 12),))
    rec = json.loads((ds / "meta" / "nexarm_stats_record.json").read_text(encoding="utf-8"))
    assert {TRACE_REL_PATH, REJECTIONS_REL_PATH} <= {m["path"] for m in rec["metadata_files"]}
    tp = ds / TRACE_REL_PATH
    pq.write_table(pq.read_table(tp), tp, compression="gzip")                                   # same rows, different bytes -> must re-bind
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "stats_record_metadata_files_bound" in r.failures and any(f"sha256_mismatch:{TRACE_REL_PATH}" == x for x in r.metrics["stats_record_metadata_problems"])


def test_camera_host_stamp_inconsistent_with_declared_age_fails(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 12),))
    tr0 = _trace(ds)
    assert tr0["tick_now_s"][0] == pytest.approx(100.02)
    _rewrite_trace(ds, lambda d: _edit_cam(d, 0, "zed_left", "host_monotonic_s", 1.0))   # reviewer's case: declared age ~0.02 kept, real age 99.02
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert not r.passed and "capture_trace_cameras_recorded" in r.failures
    probs = r.metrics["capture_trace_camera_problems"]
    assert any(p.startswith("row0:zed_left:age_from_times_out_of_range:99.02") for p in probs) and any(p.startswith("row0:zed_left:age_inconsistent:declared=") for p in probs)
    code, out = _cli(ds)
    assert code == 1 and "capture_trace_cameras_recorded" in out["failures"]
    run_rehearsal(ds, episodes=((100.0, 12),))
    _rewrite_trace(ds, lambda d: _edit_cam(d, 3, "wrist_left", "host_monotonic_s", 100.5))   # host stamp AFTER the tick: negative age
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert any(p.startswith("row3:wrist_left:age_from_times_out_of_range:-") for p in r.metrics["capture_trace_camera_problems"])
    run_rehearsal(ds, episodes=((100.0, 12),))
    _rewrite_trace(ds, lambda d: _edit_cam(d, 2, "zed_right", "age_s", json.loads(d["cameras_json"][2])["zed_right"]["age_s"] + 0.001))  # within max_age but not tick-host
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert any(p.startswith("row2:zed_right:age_inconsistent") for p in r.metrics["capture_trace_camera_problems"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")], ids=["nan", "inf", "-inf"])
def test_state_sample_time_non_finite_fails_and_none_or_finite_pass(tmp_path, bad):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 12),))
    _rewrite_trace(ds, lambda d: d["state_sample_time_s"].__setitem__(0, bad))
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_state_sample_times_valid" in r.failures and any("row0:state_sample_time_not_finite" in p for p in r.metrics["capture_trace_state_time_problems"])
    code, out = _cli(ds)
    assert code == 1
    run_rehearsal(ds, episodes=((100.0, 12),))
    _rewrite_trace(ds, lambda d: d["state_sample_time_s"].__setitem__(0, None))             # None stays legal
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.checks["capture_trace_state_sample_times_valid"]
    run_rehearsal(ds, episodes=((100.0, 12),))
    _rewrite_trace(ds, lambda d: d["state_sample_time_s"].__setitem__(5, d["tick_now_s"][5] + 1.0))   # state sampled after the tick
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert any("row5:state_sample_time_out_of_range" in p for p in r.metrics["capture_trace_state_time_problems"])


# ----------------------------------------------------------------------------- FR24-01 / FR24-02 (supervisor round 24)
def _arms_rig(tmp_path, right_names=JOINT_NAMES):
    rec = EpisodeRecorder(tmp_path / "ds", FPS, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE, max_state_age_s=0.1)
    clk = FakeClock(99.99)
    cm = rig(clk, 100.0)
    cm.open_all(first)
    arms = {"left": FakeArm(clk, 1), "right": FakeArm(clk, 2, joint_names=right_names)}
    rec.start_episode()

    def tick(t):
        clk.t = t
        cm.poll()
        return cm.select_for_tick(None, 0.06)
    return rec, clk, cm, arms, tick


def test_explicit_state_time_conflicting_with_the_samples_is_rejected_and_the_derived_time_is_min_arms_t(tmp_path):
    rec, clk, cm, arms, tick = _arms_rig(tmp_path)
    b = tick(100.02)
    clk.t = 100.012
    left = arms["left"].f.read_state()
    clk.t = 100.017
    right = arms["right"].f.read_state()
    clk.t = 100.02
    s = {"left": left, "right": right}
    ok, why = rec.record_tick(b, action=np.zeros(12), state_samples=s, state_sample_time_s=100.02 - 0.04)       # reviewer's case: tick-0.04 = 99.98
    assert not ok and len(why) == 1 and why[0].startswith("state_sample_time_conflicts_with_samples:given=99.97") and "min_arm_t=100.012" in why[0]
    assert rec.rejections["0"]["accepted"] == 0 and not list((tmp_path / "ds").rglob("*.png"))                  # no row, no image
    assert rec.record_tick(b, action=np.zeros(12), state_samples=s, state_sample_time_s=100.012) == (True, [])   # agreeing value accepted
    assert rec._ep["buffer"][0]["sst"] == 100.012 == min(left.t, right.t)
    b2 = tick(100.07)
    s2 = {a: arm.f.read_state() for a, arm in arms.items()}
    assert rec.record_tick(b2, action=np.zeros(12), state_samples=s2) == (True, [])                            # None -> derived
    assert rec._ep["buffer"][1]["sst"] == min(s2["left"].t, s2["right"].t) == 100.07
    ok, why = rec.record_tick(b2, action=np.zeros(12), state_samples=s2, state_sample_time_s=float("nan"))   # NaN is reported as invalid, never silently replaced
    assert not ok and "state_sample_time_invalid" in why and "state_seq_not_advancing:left:2<=2" in why


def test_trace_state_time_in_range_but_not_min_arms_t_fails_the_consistency_check(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 12),))
    tr = _trace(ds)
    arms = json.loads(tr["state_json"][2])["arms"]
    min_t = min(arms["left"]["t"], arms["right"]["t"])
    assert tr["state_sample_time_s"][2] == min_t
    _rewrite_trace(ds, lambda d: d["state_sample_time_s"].__setitem__(2, min_t - 0.001))                        # still finite, <= tick, within max_state_age
    from nexarm_transfer.stats_record import write_stats_record
    write_stats_record(ds, [0], "train", "test_rebind", None, {})                                                # isolate the semantic check from the metadata sha
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.checks["stats_record_metadata_files_bound"] and r.checks["capture_trace_state_sample_times_valid"]
    assert "capture_trace_state_provenance" in r.failures and any(p.startswith("row2:state_sample_time_not_min_arms_t:stored=") for p in r.metrics["capture_trace_state_problems"])
    code, out = _cli(ds)
    assert code == 1 and "capture_trace_state_provenance" in out["failures"]


def test_reversed_right_joint_names_are_mapped_by_name_not_by_position(tmp_path):
    ds = tmp_path / "ds"
    rev = tuple(reversed(JOINT_NAMES))
    rec, log, arms = run_rehearsal(ds, episodes=((100.0, 12),), right_names=rev)
    assert all(ok for *_, ok, _ in log)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.passed, r.failures
    tr = _trace(ds)
    d = pq.read_table(ds / "data" / "chunk-000" / "file-000.parquet").to_pydict()
    names = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))["features"]["observation.state"]["names"]
    for i in range(12):
        right = json.loads(tr["state_json"][i])["arms"]["right"]
        assert right["source_names"] == list(rev) and right["mapping"] == {n: f"right_{n}.pos" for n in rev}
        for src_name, src_val in zip(right["source_names"], right["source_values"]):
            assert d["observation.state"][i][names.index(f"right_{src_name}.pos")] == src_val       # the gripper value lands on right_gripper, never on right_shoulder_pan
        assert d["observation.state"][i][names.index("right_gripper.pos")] == right["source_values"][0]   # reversed source: gripper comes first
    info = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))["nexarm_rehearsal"]
    assert info["state_joint_contract"]["right"] == [f"right_{n}.pos" for n in JOINT_NAMES]


@pytest.mark.parametrize("edit, token", [
    (lambda js: js[:5], "count:5!=6,missing:gripper"),
    (lambda js: js + (js[0],), "count:7!=6,duplicate:shoulder_pan"),
    (lambda js: (dataclasses.replace(js[2], name="elbow"),) + js[:2] + js[3:], "unknown:elbow,missing:elbow_flex"),
    (lambda js: js[:5] + (dataclasses.replace(js[5], name="shoulder_pan"),), "duplicate:shoulder_pan,missing:gripper"),
], ids=["missing", "extra_duplicate", "unknown", "duplicate_replaces"])
def test_duplicate_missing_unknown_or_extra_joint_names_are_rejected(tmp_path, edit, token):
    rec, clk, cm, arms, tick = _arms_rig(tmp_path)
    b = tick(100.02)
    s = {a: arm.f.read_state() for a, arm in arms.items()}
    bad = dataclasses.replace(s["right"], joints=edit(s["right"].joints))
    ok, why = rec.record_tick(b, action=np.zeros(12), state_samples={"left": s["left"], "right": bad})
    assert not ok and why == [f"state_joint_names_invalid:right:{token}"], why
    assert rec.rejections["0"]["accepted"] == 0 and not list((tmp_path / "ds").rglob("*.png"))
    assert rec.record_tick(b, action=np.zeros(12), state_samples=s) == (True, [])                               # the genuine samples still pass


def test_prefixed_source_joint_names_are_accepted_and_normalised(tmp_path):
    rec, clk, cm, arms, tick = _arms_rig(tmp_path, right_names=tuple(f"right_{n}.pos" for n in JOINT_NAMES))
    b = tick(100.02)
    s = {a: arm.f.read_state() for a, arm in arms.items()}
    assert rec.record_tick(b, action=np.zeros(12), state_samples=s) == (True, [])
    right = rec._ep["buffer"][0]["state_json"]["arms"]["right"]
    assert right["mapping"] == {f"right_{n}.pos": f"right_{n}.pos" for n in JOINT_NAMES}


def test_trace_joint_mapping_edits_fail(tmp_path):
    ds = tmp_path / "ds"

    def edit_right(i, fn):
        def _e(d):
            sj = json.loads(d["state_json"][i])
            fn(sj["arms"]["right"])
            d["state_json"][i] = json.dumps(sj, sort_keys=True)
        return _e

    def swap_names(p):
        p["source_names"][0], p["source_names"][5] = p["source_names"][5], p["source_names"][0]        # names permuted, values and mapping not -> mapping/value disagree

    def swap_values(p):
        p["source_values"][0], p["source_values"][5] = p["source_values"][5], p["source_values"][0]

    cases = {
        "names_swapped": (edit_right(1, swap_names), "row1:right:joint_value_mismatch"),            # names permuted against the values: the gripper value would land on shoulder_pan
        "mapping_edited": (edit_right(6, lambda p: p["mapping"].__setitem__(p["source_names"][0], "right_gripper.pos")), "row6:right:joint_mapping_mismatch"),
        "values_swapped": (edit_right(2, swap_values), "row2:right:joint_value_mismatch"),
        "names_missing": (edit_right(3, lambda p: p.pop("source_names")), "row3:right:joint_names_missing"),
        "mapping_missing": (edit_right(4, lambda p: p.pop("mapping")), "row4:right:joint_names_missing"),
        "unknown_name": (edit_right(5, lambda p: p["source_names"].__setitem__(0, "elbow")), "row5:right:joint_names_invalid:unknown:elbow"),
    }
    for name, (edit, token) in cases.items():
        run_rehearsal(ds, episodes=((100.0, 8),))
        _rewrite_trace(ds, edit)
        r = check_dataset(ds, ExpectedSchema(fps=FPS))
        assert "capture_trace_state_provenance" in r.failures and any(token in p for p in r.metrics["capture_trace_state_problems"]), (name, r.metrics["capture_trace_state_problems"])


# ----------------------------------------------------------------------------- round 26: segmentation at breaks, split by capture session
def _segments(ds):
    return json.loads((ds / "meta" / "nexarm_segments.json").read_text(encoding="utf-8"))


def test_two_capture_episodes_with_a_stall_split_by_capture_session_not_by_segment(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 30), (200.0, 20)), stall={"wrist_right": (100.4, 100.8)}, train=(0,))
    segs = _segments(ds)
    assert [s["capture_episode"] for s in segs["segments"]] == [0, 0, 1] and [s["segment_index"] for s in segs["segments"]] == [0, 1, 0]
    assert segs["train_capture_episodes"] == [0] and segs["train_lerobot_episodes"] == [0, 1]
    info = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["splits"] == {"train": "0:2", "val": "2:3"}
    assert json.loads((ds / "meta" / "nexarm_splits.json").read_text(encoding="utf-8"))["sessions"] == {"0": "capture_session_1", "1": "capture_session_1", "2": "capture_session_2"}
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.passed, r.failures
    assert r.metrics["stats_provenance"].startswith("declared_train_subset") and r.metrics["capture_trace_segments"] == {"lerobot_episodes": 3, "capture_episodes": 2, "breaks": 1}
    # guard: a split that cuts the segments of ONE capture session across train / val is refused by the session rule
    info["splits"] = {"train": "0:1", "val": "1:3"}
    (ds / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "no_session_spans_two_splits" in r.failures and r.metrics["session_split_leaks"] == {"capture_session_1": ["train", "val"]}


def test_finalize_refuses_non_leading_train_capture_episodes(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ds", FPS, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE)
    clk = FakeClock(99.99)
    cm = rig(clk, 100.0, n=40)
    for k, start in enumerate((100.0, 103.0)):
        clk.t = start - 0.01
        if k:
            for role, src in cm.sources.items():
                src.extend(imaged(role, sched(role, start, n=40)))
        cm.open_all(first)
        rec.start_episode()
        clk.t = start + 0.02
        cm.poll()
        b = cm.select_for_tick(None, 0.06)
        assert b["complete"], b
        assert rec.record_tick(b, state=np.full(12, 2000.0), action=np.full(12, 2000.0))[0]
        rec.end_episode()
        cm.close_all()
    with pytest.raises(ValueError):
        rec.finalize([1])


def test_jitter_beyond_tolerance_starts_a_new_segment_without_a_large_gap(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ds", FPS, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE)
    clk = FakeClock(99.99)
    cm = rig(clk, 100.0, n=60)
    cm.open_all(first)
    rec.start_episode()
    ticks = [100.02, 100.07, 100.12, 100.19, 100.24, 100.29]       # third step is 0.07 s: +0.02 s jitter > 0.25 x period (0.0125 s), gap still <= period + tol (0.075 s)
    for t in ticks:
        clk.t = t
        cm.poll()
        b = cm.select_for_tick(None, 0.06)
        assert b["complete"], b
        assert rec.record_tick(b, state=np.full(12, t), action=np.full(12, 2000.0))[0]
    rec.end_episode()
    cm.close_all()
    rec.finalize([0])
    segs = _segments(tmp_path / "ds")["segments"]
    assert len(segs) == 2 and segs[1]["break_reason"].startswith("jitter:") and abs(segs[1]["gap_before_s"] - 0.07) < 1e-9 and segs[1]["capture_rows"] == [3, 6]
    r = check_dataset(tmp_path / "ds", ExpectedSchema(fps=FPS))
    assert r.passed, r.failures


def test_segment_metadata_edits_fail_closed(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_left": (100.4, 100.8)})
    sp = ds / "meta" / "nexarm_segments.json"
    orig = sp.read_text(encoding="utf-8")

    def mutate(fn):
        doc = json.loads(orig)
        fn(doc)
        sp.write_text(json.dumps(doc), encoding="utf-8")
        from nexarm_transfer.stats_record import write_stats_record
        write_stats_record(ds, [0, 1], "train", "test_rebind", None, {})          # isolate the semantic check from the metadata sha
        return check_dataset(ds, ExpectedSchema(fps=FPS))

    r = mutate(lambda d: d["segments"][0].__setitem__("row_to", d["segments"][0]["row_to"] + 1))
    assert "capture_trace_segments_consistent" in r.failures and any("episode0:row_range_mismatch" in p for p in r.metrics["capture_trace_segment_problems"])
    r = mutate(lambda d: d["segments"][1].__setitem__("gap_before_s", 0.05))
    assert any("episode1:gap_before_mismatch_or_not_a_break" in p for p in r.metrics["capture_trace_segment_problems"])
    r = mutate(lambda d: d["segments"][1].__setitem__("capture_session", 9))
    assert any("episode1:session_mismatch_with_splits" in p for p in r.metrics["capture_trace_segment_problems"])
    r = mutate(lambda d: d["segments"].pop())
    assert any("episode_sets_differ" in p for p in r.metrics["capture_trace_segment_problems"])
    r = mutate(lambda d: d["capture_episodes"][0].__setitem__("accepted_rows", 1))
    assert any("capture_episode0:accepted_rows_mismatch" in p for p in r.metrics["capture_trace_segment_problems"])
    sp.unlink()
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_segments_consistent" in r.failures and "segments_file_missing_or_unreadable" in r.metrics["capture_trace_segment_problems"]
    # merging two segments in the EPISODES metadata (what a reader would use for chunk bounds) is caught against segments.json
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_left": (100.4, 100.8)})
    ep_path = ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    em = pq.read_table(ep_path).to_pydict()
    em["dataset_to_index"][0] = em["dataset_to_index"][1]
    em["length"][0] = em["dataset_to_index"][1] - em["dataset_from_index"][0]
    pq.write_table(pa.table(em), ep_path)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert any("episode0:episodes_metadata_mismatch" in p for p in r.metrics["capture_trace_segment_problems"])
    # a trace tick moved so that a segment hides a real gap -> unsplit gap detected
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_left": (100.4, 100.8)})
    seg0_last = _segments(ds)["segments"][0]["n_rows"] - 1
    _rewrite_trace(ds, lambda d: d["tick_now_s"].__setitem__(seg0_last, d["tick_now_s"][seg0_last] + 0.3))
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert any("episode0:unsplit_gap_inside_segment" in p or "episode0:tick_bounds_mismatch" in p for p in r.metrics["capture_trace_segment_problems"])


def test_image_struct_bytes_tamper_is_detected_separately_from_the_file(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 8),))
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    schema = pq.read_schema(f0)
    d = pq.read_table(f0).to_pydict()
    cell = dict(d["observation.images.zed_left"][2])
    cell["bytes"] = cell["bytes"][:-1] + bytes([cell["bytes"][-1] ^ 0x01])             # embedded bytes differ from the PNG on disk
    d["observation.images.zed_left"][2] = cell
    pq.write_table(pa.table(d, schema=schema), f0)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_images_bound" in r.failures and any(p.startswith("row2:zed_left:data_column_bytes_sha256_mismatch") for p in r.metrics["capture_trace_image_problems"])
    assert not any("sha256_mismatch:images/" in p for p in r.metrics["capture_trace_image_problems"])   # the file itself is untouched


# ----------------------------------------------------------------------------- FR26-01 / FR26-02 (supervisor round 26)
from nexarm_transfer.bundle_recorder import derive_segments, validate_segmentation_policy  # noqa: E402


@pytest.mark.parametrize("kw", [
    {"segment_gap_tol_s": float("nan")}, {"tick_jitter_tol_s": float("nan")}, {"segment_gap_tol_s": float("inf")}, {"tick_jitter_tol_s": -0.01},
    {"segment_gap_tol_s": 0.05}, {"tick_jitter_tol_s": 0.025}, {"segment_gap_tol_s": -1e-9},
], ids=["gap_nan", "jitter_nan", "gap_inf", "jitter_negative", "gap_eq_period", "jitter_eq_half_period", "gap_negative"])
def test_invalid_segmentation_tolerances_are_refused_at_construction(tmp_path, kw):
    with pytest.raises(ValueError, match="invalid segmentation policy"):
        EpisodeRecorder(tmp_path / "ds", FPS, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE, **kw)
    for bad_fps in (0, -20, 20.0, True):
        with pytest.raises(ValueError):
            EpisodeRecorder(tmp_path / "ds", bad_fps, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE)
    with pytest.raises(ValueError):
        EpisodeRecorder(tmp_path / "ds", FPS, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE, task="   ")
    EpisodeRecorder(tmp_path / "ok", FPS, CAM_KEYS, ROLES, 0.06, image_shape=SHAPE, segment_gap_tol_s=0.0, tick_jitter_tol_s=0.0)      # finite, in range: accepted
    assert validate_segmentation_policy(FPS, 0.05, 0.025, 0.0125) == [] and validate_segmentation_policy(FPS, 0.04, 0.025, 0.0125) == ["period_mismatch:0.04!=1/20"]


def test_derive_segments_never_lets_a_non_finite_tolerance_hide_a_break():
    ticks = [100.02, 100.07, 100.42, 100.47, 100.47 + 0.05, 100.57, 100.62]      # the reviewer's 0.35 s break after two ticks
    assert [(a, b) for a, b, _ in derive_segments(ticks, 0.05, 0.025, 0.0125)] == [(0, 2), (2, 7)]
    segs = derive_segments(ticks, 0.05, float("nan"), 0.0125)                     # defensive: an unvalidated NaN splits at every step rather than hiding the break ...
    assert all(b - a == 1 for a, b, _ in segs)
    assert [(a, b) for a, b, _ in derive_segments(ticks, 0.05, float("inf"), 0.0125)] == [(0, 2), (2, 7)]   # +inf gap tolerance alone: the jitter rule still splits ...
    assert [(a, b) for a, b, _ in derive_segments(ticks, 0.05, float("inf"), float("inf"))] == [(0, 7)]      # ... both +inf WOULD hide the break: that is why the policy is validated everywhere
    assert validate_segmentation_policy(FPS, 0.05, float("inf"), 0.0125) == ["segment_gap_tol_s_not_finite:inf"] and validate_segmentation_policy(FPS, 0.05, float("nan"), 0.0125) == ["segment_gap_tol_s_not_finite:nan"]


def test_non_finite_policy_on_disk_fails_the_checker_even_after_rebinding(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_left": (100.4, 100.8)})
    ip = ds / "meta" / "info.json"
    info = json.loads(ip.read_text(encoding="utf-8"))
    info["nexarm_rehearsal"]["segmentation"]["segment_gap_tol_s"] = float("nan")   # json emits NaN (Python extension) - what an unvalidated writer would have produced
    info["nexarm_rehearsal"]["segmentation"]["tick_jitter_tol_s"] = float("nan")
    ip.write_text(json.dumps(info), encoding="utf-8")
    from nexarm_transfer.stats_record import write_stats_record
    write_stats_record(ds, [0, 1], "train", "test_rebind", None, {})
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert not r.passed and {"capture_trace_declared_in_info", "capture_trace_segments_consistent"} <= set(r.failures)
    assert any(p.startswith("segmentation_policy_invalid:segment_gap_tol_s_not_finite") for p in r.metrics["capture_trace_segment_problems"])
    code, out = _cli(ds)
    assert code == 1 and "capture_trace_segments_consistent" in out["failures"]


def test_segments_definition_that_hides_a_break_is_not_reproducible_from_the_policy(tmp_path):
    """The reviewer's NaN artefact: a segments definition (and episodes metadata) that merges two real segments across a 0.35 s break."""
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 30),), stall={"wrist_left": (100.4, 100.8)})
    sp = ds / "meta" / "nexarm_segments.json"
    doc = json.loads(sp.read_text(encoding="utf-8"))
    s0, s1 = doc["segments"][0], doc["segments"][1]
    merged = dict(s0, row_to=s1["row_to"], n_rows=s0["n_rows"] + s1["n_rows"], capture_rows=[s0["capture_rows"][0], s1["capture_rows"][1]], tick_end_s=s1["tick_end_s"])
    doc["segments"] = [merged]
    doc["capture_episodes"][0]["lerobot_episodes"] = [0]
    sp.write_text(json.dumps(doc), encoding="utf-8")
    ep_path = ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    em = pq.read_table(ep_path).to_pydict()
    for k in em:
        em[k] = em[k][:1]
    em["dataset_to_index"][0], em["length"][0] = merged["row_to"], merged["n_rows"]
    pq.write_table(pa.table(em), ep_path)
    _rewrite_trace(ds, lambda d: (d["episode_index"].__setitem__(slice(None), [0] * len(d["episode_index"])), d["segment_index"].__setitem__(slice(None), [0] * len(d["segment_index"])),
                                  d["frame_index"].__setitem__(slice(None), list(range(len(d["frame_index"]))))))
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    d = pq.read_table(f0).to_pydict()
    d["episode_index"] = [0] * len(d["index"])
    d["frame_index"] = list(range(len(d["index"])))
    d["timestamp"] = [i / FPS for i in range(len(d["index"]))]
    pq.write_table(pa.table(d, schema=pq.read_schema(f0)), f0)
    info_p = ds / "meta" / "info.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    info["total_episodes"] = 1
    info["splits"] = {"train": "0:1"}
    info_p.write_text(json.dumps(info), encoding="utf-8")
    sess_p = ds / "meta" / "nexarm_splits.json"
    sess = json.loads(sess_p.read_text(encoding="utf-8"))
    sess["sessions"] = {"0": sess["sessions"]["0"]}
    sess_p.write_text(json.dumps(sess), encoding="utf-8")
    from nexarm_transfer.stats_record import write_stats_record
    write_stats_record(ds, [0], "train", "test_rebind", None, {})
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_segments_consistent" in r.failures
    probs = r.metrics["capture_trace_segment_problems"]
    assert any("segments_not_reproducible_from_policy" in p for p in probs) and any("unsplit_gap_inside_segment" in p or "row_timestamp_unfaithful_to_owned_clock" in p for p in probs)


def test_task_table_text_disagreeing_with_declaration_fails(tmp_path):
    ds = tmp_path / "ds"
    run_rehearsal(ds, episodes=((100.0, 8),))
    import pandas as pd
    pd.DataFrame({"task_index": [0]}, index=pd.Index(["DIFFERENT synthetic task B"], name="task")).to_parquet(ds / "meta" / "tasks.parquet")   # info + episodes still declare task A
    from nexarm_transfer.stats_record import write_stats_record
    write_stats_record(ds, [0], "train", "test_rebind", None, {})
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert {"capture_trace_task_consistent", "episode_tasks_in_task_table"} <= set(r.failures)
    assert any(p.startswith("task_table_disagrees_with_declaration") for p in r.metrics["capture_trace_task_problems"]) and r.metrics["episode_tasks_unknown"] == ["synthetic rehearsal (no task semantics)"]
    code, out = _cli(ds)
    assert code == 1 and "capture_trace_task_consistent" in out["failures"]
    # episodes list disagreeing while the table is right
    run_rehearsal(ds, episodes=((100.0, 8),))
    ep_path = ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    em = pq.read_table(ep_path).to_pydict()
    em["tasks"] = [["another task"] for _ in em["tasks"]]
    pq.write_table(pa.table(em), ep_path)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_task_consistent" in r.failures and any("tasks_disagree_with_declaration" in p for p in r.metrics["capture_trace_task_problems"]) and "episode_tasks_in_task_table" in r.failures
    # a row's task_index pointing nowhere
    run_rehearsal(ds, episodes=((100.0, 8),))
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    d = pq.read_table(f0).to_pydict()
    d["task_index"][3] = 7
    pq.write_table(pa.table(d, schema=pq.read_schema(f0)), f0)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert "capture_trace_task_consistent" in r.failures and any("rows_task_index_unresolved_or_not_declared_task:[7]" in p for p in r.metrics["capture_trace_task_problems"]) and "task_index_values_known" in r.failures
    # declaration removed
    run_rehearsal(ds, episodes=((100.0, 8),))
    ip = ds / "meta" / "info.json"
    info = json.loads(ip.read_text(encoding="utf-8"))
    del info["nexarm_rehearsal"]["task"]
    ip.write_text(json.dumps(info), encoding="utf-8")
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert {"capture_trace_task_consistent", "capture_trace_declared_in_info"} <= set(r.failures) and "declared_task_missing_or_empty" in r.metrics["capture_trace_task_problems"]
