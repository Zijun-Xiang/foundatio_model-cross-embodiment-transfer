"""Synthetic LeRobot-v3-style datasets with injected faults for the schema / timing / split checker (M3). No real data."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nexarm_transfer.contracts import dual_arm_feature_names
from nexarm_transfer.dataset_check import ExpectedSchema, check_dataset

NAMES = dual_arm_feature_names()
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "m3_dataset_check.py"
CAMS = ("observation.images.zed_left", "observation.images.wrist_left", "observation.images.wrist_right")


def build(root: Path, n_ep=4, length=10, fps=20, train=(0, 1, 2), sessions=None, stats_from="train", mutate=None):
    """Write info/tasks/episodes/data/stats (+ nexarm_splits) the way a v3 writer lays them out; `mutate(ctx)` injects faults."""
    rng = np.random.default_rng(0)
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    sessions = sessions or {e: ("S1" if e in train else "S2") for e in range(n_ep)}
    rows = {"timestamp": [], "frame_index": [], "episode_index": [], "index": [], "task_index": [], "observation.state": [], "action": []}
    eps = {"episode_index": [], "length": [], "dataset_from_index": [], "dataset_to_index": [], "tasks": [], "data/chunk_index": [], "data/file_index": []}
    g = 0
    for e in range(n_ep):
        base = rng.uniform(800, 3200, size=12)
        for i in range(length):
            rows["timestamp"].append(i / fps)
            rows["frame_index"].append(i)
            rows["episode_index"].append(e)
            rows["index"].append(g)
            rows["task_index"].append(0)
            rows["observation.state"].append((base + rng.normal(0, 20, 12)).astype(np.float32).tolist())
            rows["action"].append((base + rng.normal(0, 25, 12)).astype(np.float32).tolist())
            g += 1
        eps["episode_index"].append(e)
        eps["length"].append(length)
        eps["dataset_from_index"].append(e * length)
        eps["dataset_to_index"].append((e + 1) * length)
        eps["tasks"].append(["pick the cube"])
        eps["data/chunk_index"].append(0)
        eps["data/file_index"].append(0)
    ctx = {"rows": rows, "eps": eps, "info": None, "stats": None, "splits": None, "tasks": ["pick the cube"]}
    val = [e for e in range(n_ep) if e not in train]
    info = {
        "codebase_version": "v3.0", "robot_type": "nexarm_dual", "fps": fps, "total_episodes": n_ep, "total_frames": n_ep * length, "total_tasks": 1,
        "chunks_size": 1000, "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "splits": {"train": f"0:{len(train)}", "val": f"{len(train)}:{n_ep}"} if val else {"train": f"0:{n_ep}"},
        "features": {
            "observation.state": {"dtype": "float32", "shape": [12], "names": NAMES}, "action": {"dtype": "float32", "shape": [12], "names": NAMES},
            **{k: {"dtype": "video", "shape": [3, 480, 640], "names": ["channels", "height", "width"]} for k in CAMS},
            "timestamp": {"dtype": "float32", "shape": [1]}, "frame_index": {"dtype": "int64", "shape": [1]}, "episode_index": {"dtype": "int64", "shape": [1]}, "index": {"dtype": "int64", "shape": [1]}, "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    ctx["info"] = info
    ctx["splits"] = {"sessions": {str(e): s for e, s in sessions.items()}, "note": "episode -> capture session; splits must not cut a session"}
    if mutate:
        mutate(ctx)
    keep = [i for i, (s, a) in enumerate(zip(ctx["rows"]["observation.state"], ctx["rows"]["action"])) if len(s) == 12 and len(a) == 12]
    st = np.asarray([ctx["rows"]["observation.state"][i] for i in keep], dtype=float)
    ac = np.asarray([ctx["rows"]["action"][i] for i in keep], dtype=float)
    ei = np.asarray([ctx["rows"]["episode_index"][i] for i in keep])
    sel = np.isin(ei, np.asarray(list(train))) if stats_from == "train" else np.ones(len(ei), bool)
    stats = {k: {"mean": a[sel].mean(axis=0).tolist(), "std": a[sel].std(axis=0).tolist(), "min": a[sel].min(axis=0).tolist(), "max": a[sel].max(axis=0).tolist(), "count": [int(sel.sum())]} for k, a in (("observation.state", st), ("action", ac))}
    if ctx["stats"] is None:
        ctx["stats"] = stats
    (root / "meta" / "info.json").write_text(json.dumps(ctx["info"]), encoding="utf-8")
    (root / "meta" / "stats.json").write_text(json.dumps(ctx["stats"]), encoding="utf-8")
    (root / "meta" / "nexarm_splits.json").write_text(json.dumps(ctx["splits"]), encoding="utf-8")
    pq.write_table(pa.table({"task": ctx["tasks"], "task_index": list(range(len(ctx["tasks"])))}), root / "meta" / "tasks.parquet")
    pq.write_table(pa.table(ctx["eps"]), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table(ctx["rows"]), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def test_clean_synthetic_dataset_passes(tmp_path):
    build(tmp_path / "ds")
    r = check_dataset(tmp_path / "ds", ExpectedSchema(fps=20))
    assert r.passed, r.failures
    assert r.metrics["episodes"]["n"] == 4 and r.metrics["timestamp_step_violations"] == 0
    assert len(r.metrics["state"]["saturation_ratio_at_raw_limits"]) == 12 and r.metrics["session_split_leaks"] == {}
    assert r.metrics["stats_vs_recomputed"]["observation.state"]["train_only_max_abs_diff"] < 1e-6


def _ts_jump(ctx):
    ctx["rows"]["timestamp"][5] += 0.03


def _ts_backwards(ctx):
    ctx["rows"]["timestamp"][7] = ctx["rows"]["timestamp"][6] - 0.01


def _frame_index_gap(ctx):
    ctx["rows"]["frame_index"][3] = 7


def _episode_length_mismatch(ctx):
    ctx["eps"]["length"][1] = 9


def _episode_index_gap(ctx):
    ctx["eps"]["episode_index"][2] = 5


def _nan_state(ctx):
    ctx["rows"]["observation.state"][4][2] = float("nan")


def _wrong_dim(ctx):
    ctx["rows"]["action"][0] = ctx["rows"]["action"][0][:6]


def _bad_task_index(ctx):
    ctx["rows"]["task_index"][2] = 9


def _fps_wrong(ctx):
    ctx["info"]["fps"] = 30


def _codebase_v2(ctx):
    ctx["info"]["codebase_version"] = "v2.1"


def _names_wrong(ctx):
    ctx["info"]["features"]["observation.state"]["names"] = NAMES[6:] + NAMES[:6]


def _camera_missing(ctx):
    ctx["info"]["features"].pop(CAMS[1])


def _frame_level_split(ctx):
    ctx["info"]["splits"] = {"train": "0:25", "val": "25:40"}       # ranges beyond the episode count = frame ranges in disguise


def _overlapping_split(ctx):
    ctx["info"]["splits"] = {"train": "0:3", "val": "2:4"}


def _session_leak(ctx):
    ctx["splits"]["sessions"]["3"] = "S1"                           # episode 3 is in val but shares session S1 with the train episodes


def _saturated(ctx):
    for row in ctx["rows"]["observation.state"]:
        row[0] = 4095.0


def _global_index_broken(ctx):
    ctx["rows"]["index"][10] = 99


def _total_frames_wrong(ctx):
    ctx["info"]["total_frames"] = 41


def _empty_task(ctx):
    ctx["tasks"] = [""]


@pytest.mark.parametrize("mutate, expected_failure", [
    (_ts_jump, "timestamp_step_matches_fps"),
    (_ts_backwards, "timestamps_strictly_increasing"),
    (_frame_index_gap, "frame_index_per_episode"),
    (_episode_length_mismatch, "episode_rows_match_lengths"),
    (_episode_index_gap, "episode_index_contiguous_from_zero"),
    (_nan_state, "state_finite"),
    (_wrong_dim, "action_dim_12"),
    (_bad_task_index, "task_index_values_known"),
    (_fps_wrong, "info_fps_matches"),
    (_codebase_v2, "info_codebase_v3"),
    (_names_wrong, "state_feature_shape_and_names"),
    (_camera_missing, "camera_features_present"),
    (_frame_level_split, "splits_are_episode_ranges_non_overlapping"),
    (_overlapping_split, "splits_are_episode_ranges_non_overlapping"),
    (_session_leak, "no_session_spans_two_splits"),
    (_saturated, "state_saturation_below_warn"),
    (_global_index_broken, "global_index_contiguous"),
    (_total_frames_wrong, "info_total_frames_matches"),
    (_empty_task, "tasks_present_nonempty"),
])
def test_injected_faults_are_detected(tmp_path, mutate, expected_failure):
    build(tmp_path / "ds", mutate=mutate)
    r = check_dataset(tmp_path / "ds", ExpectedSchema(fps=20))
    assert not r.passed
    assert expected_failure in r.failures, r.failures


def test_stats_computed_from_all_episodes_are_rejected(tmp_path):
    build(tmp_path / "ds", stats_from="all")
    r = check_dataset(tmp_path / "ds", ExpectedSchema(fps=20))
    assert "stats_match_train_only" in r.failures and "stats_not_from_all_episodes" in r.failures
    assert r.metrics["stats_vs_recomputed"]["observation.state"]["all_episodes_max_abs_diff"] < 1e-6


def test_missing_session_file_is_a_failure_with_a_note(tmp_path):
    build(tmp_path / "ds")
    (tmp_path / "ds" / "meta" / "nexarm_splits.json").unlink()
    r = check_dataset(tmp_path / "ds")
    assert "no_session_spans_two_splits" in r.failures and any("nexarm_splits.json" in n for n in r.notes)


def test_missing_dataset_fails_everything_without_raising(tmp_path):
    r = check_dataset(tmp_path / "nothing")
    assert not r.passed and "info_present" in r.failures and "data_table_present" in r.failures


def test_cli_exit_codes(tmp_path):
    good = build(tmp_path / "good")
    bad = build(tmp_path / "bad", mutate=_ts_jump)
    out = tmp_path / "rep.json"
    r1 = subprocess.run([sys.executable, str(SCRIPT), "--root", str(good), "--fps", "20", "--out", str(out)], capture_output=True, text=True, encoding="utf-8", timeout=120)
    r2 = subprocess.run([sys.executable, str(SCRIPT), "--root", str(bad), "--fps", "20"], capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r1.returncode == 0 and json.loads(out.read_text(encoding="utf-8"))["passed"] is True
    assert r2.returncode == 1 and "timestamp_step_matches_fps" in json.loads(r2.stdout.strip().splitlines()[-1])["failures"]
