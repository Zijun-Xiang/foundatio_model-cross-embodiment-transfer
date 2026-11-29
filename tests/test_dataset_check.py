"""Synthetic LeRobot-v3-style datasets with injected faults for the schema / timing / split checker (M3). No real data."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nexarm_transfer.contracts import dual_arm_feature_names
from nexarm_transfer.dataset_check import ExpectedSchema, check_dataset
from nexarm_transfer.synthetic_dataset import write_synthetic_v3_dataset

NAMES = dual_arm_feature_names()
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "m3_dataset_check.py"
CAMS = ("observation.images.zed_left", "observation.images.wrist_left", "observation.images.wrist_right")


def build(root: Path, **kw):
    return write_synthetic_v3_dataset(root, **kw)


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


PLOTS = ROOT / "scripts" / "m3_trajectory_plots.py"


def test_trajectory_plots_render_from_a_dataset(tmp_path):
    ds = build(tmp_path / "ds", n_ep=3, length=25)
    out = tmp_path / "plots"
    r = subprocess.run([sys.executable, str(PLOTS), "--root", str(ds), "--out", str(out), "--max-episodes", "2"], capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert r.returncode == 0, r.stderr[-800:]
    idx = json.loads((out / "plots_index.json").read_text(encoding="utf-8"))
    assert len(idx["files"]) == 3 and (out / "episode_0000_state_action.png").exists() and (out / "state_histograms.png").exists()
