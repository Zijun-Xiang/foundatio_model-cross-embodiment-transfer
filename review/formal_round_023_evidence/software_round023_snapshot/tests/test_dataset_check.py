"""Synthetic LeRobot-v3-style datasets with injected faults for the schema / timing / split checker (M3). No real data."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nexarm_transfer.contracts import dual_arm_feature_names
from nexarm_transfer.dataset_check import ExpectedSchema, check_dataset
from nexarm_transfer.stats_record import RECORD_REL_PATH, write_stats_record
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
    assert r.metrics["stats_provenance"] == "declared_train_subset_recomputed_consistent_history_self_declared" and r.checks["episode_rows_bound_to_metadata_ranges"]
    assert all(r.checks[k] for k in r.checks if k.startswith("stats_record_")) and r.checks["stats_record_inventory_bound"] and r.checks["stats_record_count_present_and_matches"]
    assert r.metrics["stats_record_generation_history"].startswith("self_declared") and r.metrics["stats_record_generator"]["verified"]["module_sha256_matches_local_source"] is True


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
    assert "stats_numeric_match_train_only" in r.failures and "stats_all_episode_contamination_not_detected" in r.failures
    assert r.metrics["stats_vs_recomputed"]["observation.state"]["all_episodes_max_abs_diff"] < 1e-6
    # the HONEST record says split "all" over episodes 0..3 -> the binding to info's train split fails; the recomputation itself matches
    assert "stats_record_split_matches_info" in r.failures and r.checks["stats_record_recomputed_matches"] and r.metrics["stats_provenance"].startswith("record_binding_failed:")


# ----------------------------------------------------------------------------- FR12-03: non-finite values
def _ts_nan_first(ctx):
    ctx["rows"]["timestamp"][0] = float("nan")


def _ts_null_mid(ctx):
    ctx["rows"]["timestamp"][5] = None


def _ts_inf_last(ctx):
    ctx["rows"]["timestamp"][-1] = float("inf")


def _std_null(ctx):
    ctx["stats"] = "PLACEHOLDER"


@pytest.mark.parametrize("mutate", [_ts_nan_first, _ts_null_mid, _ts_inf_last])
def test_non_finite_timestamps_fail_and_cli_is_nonzero(tmp_path, mutate):
    ds = build(tmp_path / "ds", mutate=mutate)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "timestamps_finite" in r.failures and not r.passed
    code, out = _run_main_root(ds)
    assert code == 1 and "timestamps_finite" in out["failures"]


@pytest.mark.parametrize("field, value", [("std", None), ("mean", float("inf")), ("min", float("nan")), ("max", "x")])
def test_non_finite_or_malformed_stats_fail_and_cli_is_nonzero(tmp_path, field, value):
    ds = build(tmp_path / "ds")
    sp = ds / "meta" / "stats.json"
    st = json.loads(sp.read_text(encoding="utf-8"))
    st["observation.state"][field] = [value] * 12
    sp.write_text(json.dumps(st), encoding="utf-8")
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_values_finite_and_shaped" in r.failures and not r.passed
    code, out = _run_main_root(ds)
    assert code == 1 and "stats_values_finite_and_shaped" in out["failures"]


def test_negative_std_and_min_above_max_fail(tmp_path):
    ds = build(tmp_path / "ds")
    sp = ds / "meta" / "stats.json"
    st = json.loads(sp.read_text(encoding="utf-8"))
    st["action"]["std"][3] = -1.0
    sp.write_text(json.dumps(st), encoding="utf-8")
    assert "stats_values_finite_and_shaped" in check_dataset(ds).failures


# ----------------------------------------------------------------------------- FR12-04: metadata ranges bound to rows
def _swap_episode_blocks(ctx):
    rows = ctx["rows"]
    n = 10
    for k in rows:
        rows[k] = rows[k][n:2 * n] + rows[k][:n] + rows[k][2 * n:]
    rows["index"] = list(range(len(rows["index"])))           # global index renumbered, metadata untouched


def _interleave_rows(ctx):
    rows = ctx["rows"]
    order = [0, 10, 1, 11, 2, 12] + list(range(3, 10)) + list(range(13, 20)) + list(range(20, 40))
    for k in rows:
        rows[k] = [rows[k][i] for i in order]
    rows["index"] = list(range(len(rows["index"])))


def _shift_endpoints(ctx):
    ctx["eps"]["dataset_from_index"][1] = 9
    ctx["eps"]["dataset_to_index"][0] = 9
    ctx["eps"]["length"][0] = 9
    ctx["eps"]["length"][1] = 11


def _wrong_file_declared(ctx):
    ctx["eps"]["data/file_index"][2] = 7


@pytest.mark.parametrize("mutate, expected_failure", [
    (_swap_episode_blocks, "episode_rows_bound_to_metadata_ranges"),
    (_interleave_rows, "episode_rows_bound_to_metadata_ranges"),
    (_shift_endpoints, "episode_rows_bound_to_metadata_ranges"),
    (_wrong_file_declared, "episode_rows_in_declared_file"),
])
def test_metadata_ranges_are_bound_to_the_actual_rows(tmp_path, mutate, expected_failure):
    ds = build(tmp_path / "ds", mutate=mutate)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert expected_failure in r.failures and r.metrics["metadata_range_conflicts"], r.failures
    code, out = _run_main_root(ds)
    assert code == 1 and expected_failure in out["failures"]


def test_two_data_files_with_correct_declarations_pass(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds = build(tmp_path / "ds")
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    tbl = pq.read_table(f0)
    first, second = tbl.slice(0, 20), tbl.slice(20, 20)
    pq.write_table(first, f0)
    pq.write_table(second, ds / "data" / "chunk-000" / "file-001.parquet")
    ep_path = ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    eps = pq.read_table(ep_path).to_pydict()
    eps["data/file_index"] = [0, 0, 1, 1]
    pq.write_table(pa.table(eps), ep_path)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert not r.passed and "stats_record_data_files_bound" in r.failures and any("unlisted" in p for p in r.metrics["stats_record_file_problems"])   # the record still describes ONE file
    write_stats_record(ds, [0, 1, 2], "train", "test_rewrite", None, {"files": 2})                                                                         # re-bind after the rewrite
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.passed, r.failures
    assert r.metrics["stats_provenance"] == "declared_train_subset_recomputed_consistent_history_self_declared" and len(json.loads((ds / "meta" / "nexarm_stats_record.json").read_text(encoding="utf-8"))["data_files"]) == 2


# ----------------------------------------------------------------------------- FR12-05: identical statistics -> provenance unknown, numeric pass
def test_identical_train_and_all_statistics_report_unknown_provenance(tmp_path):
    def same_values(ctx):
        base = ctx["rows"]["observation.state"][:10]
        base_a = ctx["rows"]["action"][:10]
        ctx["rows"]["observation.state"] = [list(v) for _ in range(4) for v in base]
        ctx["rows"]["action"] = [list(v) for _ in range(4) for v in base_a]
    ds = build(tmp_path / "ds", mutate=same_values, record=False)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.checks["stats_numeric_match_train_only"] and r.metrics["stats_provenance"] == "undetermined_identical_statistics"
    assert r.passed and any("UNKNOWN" in n for n in r.notes) and r.metrics["stats_record"] == "absent"
    # with a record the numeric check is evaluated against the DECLARED subset of the bound files; it is consistent, but the record
    # cannot exclude an equivalent input set with identical statistics, so generation history stays self-declared (FR20-02)
    ds2 = build(tmp_path / "ds2", mutate=same_values)
    r2 = check_dataset(ds2, ExpectedSchema(fps=20))
    assert r2.passed and r2.metrics["stats_provenance"] == "declared_train_subset_recomputed_consistent_history_self_declared" and r2.metrics["stats_record_generation_history"].startswith("self_declared")


def _run_main_root(ds):
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(ds), "--fps", "20"], capture_output=True, text=True, encoding="utf-8", timeout=120)
    out = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
    return r.returncode, out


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


# ----------------------------------------------------------------------------- stats generation record (round 20): bound provenance, recomputed fail-closed
def _load_record(ds):
    return json.loads((ds / RECORD_REL_PATH).read_text(encoding="utf-8"))


def _save_record(ds, rec):
    (ds / RECORD_REL_PATH).write_text(json.dumps(rec), encoding="utf-8")


def test_record_absent_keeps_numeric_only_unknown_provenance(tmp_path):
    ds = build(tmp_path / "ds", record=False)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.passed and r.metrics["stats_record"] == "absent" and r.metrics["stats_provenance"] == "train_only_numeric_match_contamination_not_detected"
    assert not any(k.startswith("stats_record_") for k in r.checks) and any("no meta/nexarm_stats_record.json" in n for n in r.notes)


def test_record_contents_are_bound_to_the_actual_files(tmp_path):
    ds = build(tmp_path / "ds")
    rec = _load_record(ds)
    assert rec["record_version"] == 2 and rec["split"]["name"] == "train" and rec["split"]["episodes"] == [0, 1, 2] and "self-declared" in rec["split"]["declared_by"]
    assert {m["path"] for m in rec["metadata_files"]} == {"meta/info.json", "meta/tasks.parquet", "meta/nexarm_splits.json", "meta/episodes/chunk-000/file-000.parquet"}
    assert [f["path"] for f in rec["data_files"]] == ["data/chunk-000/file-000.parquet"] and rec["data_files"][0]["contributes"] and rec["data_files"][0]["rows_contributing"] == 30
    assert [k["key"] for k in rec["keys"]] == ["observation.state", "action"] and rec["keys"][0]["dims"] == [12] and rec["keys"][0]["names"] == NAMES
    assert rec["generator"]["name"].endswith("write_synthetic_v3_dataset") and rec["generator"]["parameters"]["synthetic"] is True and len(rec["generator"]["module_sha256"]) == 64
    assert len(rec["stats_file"]["sha256"]) == 64


def test_dishonest_record_claiming_train_over_all_episode_statistics_fails_recomputation(tmp_path):
    ds = build(tmp_path / "ds", stats_from="all")
    rec = _load_record(ds)
    rec["split"] = {"name": "train", "episodes": [0, 1, 2], "declared_in": "meta/info.json splits"}   # lie about the split: the numbers do not recompute (inventory fields also disagree)
    _save_record(ds, rec)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.checks["stats_record_split_matches_info"] and not r.checks["stats_record_recomputed_matches"] and "stats_record_recomputed_matches" in r.failures
    assert r.metrics["stats_record_recomputed_max_abs_diff"]["observation.state"] > 1e-3


def test_tampered_data_file_breaks_the_record_binding_and_cli_exits_1(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds = build(tmp_path / "ds")
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    d = pq.read_table(f0).to_pydict()
    d["action"][3] = [v + 1.0 for v in d["action"][3]]                      # one row changed after the record was written
    pq.write_table(pa.table(d), f0)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_data_files_bound" in r.failures and any(p.startswith("sha256_mismatch:") for p in r.metrics["stats_record_file_problems"])
    assert r.metrics["stats_provenance"].startswith("record_binding_failed:")
    code, out = _run_main_root(ds)
    assert code == 1 and "stats_record_data_files_bound" in out["failures"]


def test_tampered_stats_file_breaks_sha_and_recomputation(tmp_path):
    ds = build(tmp_path / "ds")
    sp = ds / "meta" / "stats.json"
    st = json.loads(sp.read_text(encoding="utf-8"))
    st["observation.state"]["mean"][0] += 5.0
    sp.write_text(json.dumps(st), encoding="utf-8")
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_stats_file_bound" in r.failures and "stats_record_recomputed_matches" in r.failures and "stats_numeric_match_train_only" in r.failures


def _rec_wrong_episodes(rec):
    rec["split"]["episodes"] = [0, 1, 2, 3]


def _rec_wrong_split_name(rec):
    rec["split"]["name"] = "all"


def _rec_key_order_swapped(rec):
    rec["keys"] = [dict(rec["keys"][1], order=0), dict(rec["keys"][0], order=1)]


def _rec_dims_wrong(rec):
    rec["keys"][0]["dims"] = [6]


def _rec_missing_file_listed(rec):
    rec["data_files"].append({"path": "data/chunk-000/file-009.parquet", "sha256": "0" * 64, "rows": 1, "episodes_present": [9], "rows_contributing": 0, "contributes": False})


def _rec_file_unlisted(rec):
    rec["data_files"] = []


def _rec_bad_sha(rec):
    rec["data_files"][0]["sha256"] = "f" * 64


def _rec_version(rec):
    rec["record_version"] = 99


def _rec_generator_missing(rec):
    rec["generator"] = {"parameters": {}}


def _rec_conventions_changed(rec):
    rec["numeric_conventions"]["std"] = "sample standard deviation (ddof=1)"


@pytest.mark.parametrize("mutate, expected_failure", [
    (_rec_wrong_episodes, "stats_record_split_matches_info"),
    (_rec_wrong_split_name, "stats_record_split_matches_info"),
    (_rec_key_order_swapped, "stats_record_keys_bound"),
    (_rec_dims_wrong, "stats_record_keys_bound"),
    (_rec_missing_file_listed, "stats_record_data_files_bound"),
    (_rec_file_unlisted, "stats_record_data_files_bound"),
    (_rec_bad_sha, "stats_record_data_files_bound"),
    (_rec_version, "stats_record_version_supported"),
    (_rec_generator_missing, "stats_record_generator_declared"),
    (_rec_conventions_changed, "stats_record_conventions_declared"),
])
def test_record_mutations_fail_closed(tmp_path, mutate, expected_failure):
    ds = build(tmp_path / "ds")
    rec = _load_record(ds)
    mutate(rec)
    _save_record(ds, rec)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert expected_failure in r.failures, r.failures
    assert not r.passed and r.metrics["stats_provenance"].startswith("record_binding_failed:") and expected_failure in r.metrics["stats_provenance"]


def test_unreadable_record_fails_closed(tmp_path):
    ds = build(tmp_path / "ds")
    (ds / RECORD_REL_PATH).write_text("{not json", encoding="utf-8")
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_readable" in r.failures and r.metrics["stats_record"].startswith("unreadable:")


def test_stats_key_order_in_stats_json_must_match_the_record(tmp_path):
    ds = build(tmp_path / "ds")
    sp = ds / "meta" / "stats.json"
    st = json.loads(sp.read_text(encoding="utf-8"))
    reordered = {"action": st["action"], "observation.state": st["observation.state"]}
    sp.write_text(json.dumps(reordered), encoding="utf-8")
    write_stats_record(ds, [0, 1, 2], "train", "test", None, {})                       # record re-bound to the reordered file: sha matches ...
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.checks["stats_record_stats_file_bound"] and "stats_record_keys_bound" in r.failures   # ... but the key order no longer matches the declared order


# ----------------------------------------------------------------------------- FR20-01: inventory fields and count are validated, not copied
def _inv_rows(rec):
    rec["data_files"][0]["rows"] = 9999


def _inv_episodes(rec):
    rec["data_files"][0]["episodes_present"] = [999]


def _inv_contributing(rec):
    rec["data_files"][0]["rows_contributing"] = 0


def _inv_contributes(rec):
    rec["data_files"][0]["contributes"] = False


def _inv_all_wrong(rec):
    rec["data_files"][0].update({"rows": 9999, "episodes_present": [999], "rows_contributing": 0, "contributes": False})


def _inv_field_missing(rec):
    del rec["data_files"][0]["rows_contributing"]


def _inv_invalid_type(rec):
    rec["data_files"][0]["rows"] = "40"


def _inv_inconsistent_flag(rec):
    rec["data_files"][0]["contributes"] = False          # rows_contributing stays 30 -> internally inconsistent as well as wrong


@pytest.mark.parametrize("mutate, token", [
    (_inv_rows, "rows:mismatch"), (_inv_episodes, "episodes_present:mismatch"), (_inv_contributing, "rows_contributing:mismatch"), (_inv_contributes, "contributes:mismatch"),
    (_inv_all_wrong, "rows:mismatch"), (_inv_field_missing, "rows_contributing:missing"), (_inv_invalid_type, "rows:invalid"), (_inv_inconsistent_flag, "contributes:inconsistent_with_rows_contributing"),
])
def test_wrong_inventory_fields_fail_closed_and_cli_exits_1(tmp_path, mutate, token):
    ds = build(tmp_path / "ds")
    rec = _load_record(ds)
    mutate(rec)
    _save_record(ds, rec)                                                  # data, stats and their hashes untouched: only the record's claims are wrong
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_inventory_bound" in r.failures and any(token in p for p in r.metrics["stats_record_inventory_problems"]), r.metrics["stats_record_inventory_problems"]
    assert r.checks["stats_record_data_files_bound"] and r.checks["stats_record_recomputed_matches"]      # the hashes and numbers are still fine: the INVENTORY claim is what fails
    assert r.metrics["stats_provenance"].startswith("record_binding_failed:") and "stats_record_inventory_bound" in r.metrics["stats_provenance"]
    if mutate is _inv_all_wrong:
        code, out = _run_main_root(ds)
        assert code == 1 and "stats_record_inventory_bound" in out["failures"]


def _rebind_after_stats_edit(ds, edit):
    sp = ds / "meta" / "stats.json"
    st = json.loads(sp.read_text(encoding="utf-8"))
    edit(st)
    sp.write_text(json.dumps(st), encoding="utf-8")
    write_stats_record(ds, [0, 1, 2], "train", "nexarm_transfer.synthetic_dataset.write_synthetic_v3_dataset", ROOT / "src" / "nexarm_transfer" / "synthetic_dataset.py", {"rebound": True})


def test_missing_count_fails_even_with_a_matching_stats_hash(tmp_path):
    ds = build(tmp_path / "ds")

    def drop_count(st):
        for k in ("observation.state", "action"):
            del st[k]["count"]
    _rebind_after_stats_edit(ds, drop_count)                                # the record's stats sha256 now matches the count-less file
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.checks["stats_record_stats_file_bound"] and r.checks["stats_record_recomputed_matches"]
    assert "stats_record_count_present_and_matches" in r.failures and any(p.endswith("count:missing") for p in r.metrics["stats_record_count_problems"])
    code, out = _run_main_root(ds)
    assert code == 1 and "stats_record_count_present_and_matches" in out["failures"]


@pytest.mark.parametrize("bad, token", [([29], "mismatch:stored=29,actual=30"), ([30, 30], "invalid"), (30, "invalid"), ([30.0], "invalid")], ids=["wrong", "two_elements", "scalar", "float"])
def test_wrong_or_malformed_count_fails_and_correct_count_passes(tmp_path, bad, token):
    ds = build(tmp_path / "ds")
    r0 = check_dataset(ds, ExpectedSchema(fps=20))
    assert r0.passed and json.loads((ds / "meta" / "stats.json").read_text(encoding="utf-8"))["observation.state"]["count"] == [30]   # positive control: 3 train episodes x 10 rows

    def set_count(st):
        st["observation.state"]["count"] = bad
    _rebind_after_stats_edit(ds, set_count)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_count_present_and_matches" in r.failures and any(token in p for p in r.metrics["stats_record_count_problems"]), r.metrics["stats_record_count_problems"]


# ----------------------------------------------------------------------------- FR20-02: history is self-declared; generator declared vs verified; metadata files bound
def test_identical_statistics_from_a_different_subset_pass_numerically_but_history_is_not_claimed(tmp_path):
    """Reviewer's control: four episodes with identical values, info declares train = 0,1 (20 rows). Statistics computed from
    the held-out episodes 2,3 (also 20 rows) are numerically identical. An honest 'val' record fails; a record re-declared
    as train 0,1 passes - correctly as CONSISTENCY, while the history label must stay self-declared."""
    import pyarrow.parquet as pq

    def same_values(ctx):
        base = ctx["rows"]["observation.state"][:10]
        base_a = ctx["rows"]["action"][:10]
        ctx["rows"]["observation.state"] = [list(v) for _ in range(4) for v in base]
        ctx["rows"]["action"] = [list(v) for _ in range(4) for v in base_a]
    ds = build(tmp_path / "ds", train=(0, 1), mutate=same_values, record=False)
    from nexarm_transfer.stats_record import compute_statistics
    heldout, _ = compute_statistics(ds, [2, 3], ["observation.state", "action"])
    (ds / "meta" / "stats.json").write_text(json.dumps(heldout), encoding="utf-8")        # statistics REALLY computed from the held-out episodes
    write_stats_record(ds, [2, 3], "val", "test", None, {})                                # honest record -> split binding fails
    r_honest = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_split_matches_info" in r_honest.failures and not r_honest.passed
    write_stats_record(ds, [0, 1], "train", "test", None, {})                              # re-declared as train 0,1: same data, same stats, hashes unchanged
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.passed and r.checks["stats_record_recomputed_matches"] and r.checks["stats_record_count_present_and_matches"]
    assert r.metrics["stats_provenance"] == "declared_train_subset_recomputed_consistent_history_self_declared"
    assert r.metrics["stats_record_generation_history"].startswith("self_declared") and "cannot be excluded" in r.metrics["stats_record_generation_history"]
    assert "does NOT establish how stats.json was historically produced" in r.metrics["stats_provenance_note"]
    assert "train_only" not in r.metrics["stats_provenance"] and "proves" not in r.metrics["stats_provenance_note"]
    assert pq.read_table(ds / "data" / "chunk-000" / "file-000.parquet").num_rows == 40


@pytest.mark.parametrize("field, value, check", [
    ("module_sha256", "not-a-sha256", "stats_record_generator_declared"),
    ("git_commit", "not-a-commit", "stats_record_generator_declared"),
    ("module_sha256", "0" * 64, "stats_record_generator_module_hash_verified"),
], ids=["sha_format", "commit_format", "sha_well_formed_but_wrong"])
def test_generator_block_is_checked_for_format_and_resolvable_module_hash(tmp_path, field, value, check):
    ds = build(tmp_path / "ds")
    rec = _load_record(ds)
    rec["generator"][field] = value
    _save_record(ds, rec)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert check in r.failures, r.failures
    g = r.metrics["stats_record_generator"]
    assert g["declared"][field] == value and g["verified"]["generator_execution_history"] == "unverifiable from the record"


def test_unresolvable_generator_is_declared_only_not_verified(tmp_path):
    ds = build(tmp_path / "ds")
    write_stats_record(ds, [0, 1, 2], "train", "some_external_exporter v1", None, {"x": 1})
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.passed and "stats_record_generator_module_hash_verified" not in r.checks
    g = r.metrics["stats_record_generator"]["verified"]
    assert g["module_resolved_locally"] is False and g["module_sha256_matches_local_source"] is None


@pytest.mark.parametrize("rel", ["meta/info.json", "meta/nexarm_splits.json", "meta/episodes/chunk-000/file-000.parquet"])
def test_metadata_files_are_bound_by_hash(tmp_path, rel):
    import pyarrow.parquet as pq

    ds = build(tmp_path / "ds")
    p = ds / rel
    if p.suffix == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        p.write_text(json.dumps(d, indent=1), encoding="utf-8")          # semantically identical re-encoding -> must re-bind
    else:
        pq.write_table(pq.read_table(p), p, compression="gzip")            # same rows, different bytes
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_metadata_files_bound" in r.failures and any(x == f"sha256_mismatch:{rel}" for x in r.metrics["stats_record_metadata_problems"])
    write_stats_record(ds, [0, 1, 2], "train", "test", None, {})
    assert check_dataset(ds, ExpectedSchema(fps=20)).passed


def test_metadata_file_unlisted_or_missing_fails(tmp_path):
    ds = build(tmp_path / "ds")
    rec = _load_record(ds)
    rec["metadata_files"] = [m for m in rec["metadata_files"] if m["path"] != "meta/nexarm_splits.json"]
    _save_record(ds, rec)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_metadata_files_bound" in r.failures and "unlisted:meta/nexarm_splits.json" in r.metrics["stats_record_metadata_problems"]


# ----------------------------------------------------------------------------- FR21-01: duplicate record paths never shadow an entry
BAD_INV = {"rows": 9999, "episodes_present": [999], "rows_contributing": 0, "contributes": False}


@pytest.mark.parametrize("order", ["bad_then_good", "good_then_bad", "good_then_good"])
def test_duplicate_data_file_paths_are_rejected_regardless_of_order(tmp_path, order):
    ds = build(tmp_path / "ds")
    rec = _load_record(ds)
    good = dict(rec["data_files"][0])
    bad = dict(good, **BAD_INV)
    rec["data_files"] = {"bad_then_good": [bad, good], "good_then_bad": [good, bad], "good_then_good": [good, dict(good)]}[order]
    _save_record(ds, rec)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_data_files_bound" in r.failures and f"duplicate_path:{good['path']}" in r.metrics["stats_record_file_problems"]
    assert r.metrics["stats_record_duplicate_paths"] == [good["path"]] and not r.checks["stats_record_inventory_bound"]
    assert not r.passed and r.metrics["stats_provenance"].startswith("record_binding_failed:")
    code, out = _run_main_root(ds)
    assert code == 1 and "stats_record_data_files_bound" in out["failures"]


def test_duplicate_metadata_paths_are_rejected(tmp_path):
    ds = build(tmp_path / "ds")
    rec = _load_record(ds)
    rec["metadata_files"].append(dict(rec["metadata_files"][0]))
    _save_record(ds, rec)
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert "stats_record_metadata_files_bound" in r.failures and any(x.startswith("duplicate_path:") for x in r.metrics["stats_record_metadata_problems"])


def test_distinct_file_entries_still_pass_as_positive_control(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds = build(tmp_path / "ds")
    f0 = ds / "data" / "chunk-000" / "file-000.parquet"
    tbl = pq.read_table(f0)
    pq.write_table(tbl.slice(0, 20), f0)
    pq.write_table(tbl.slice(20, 20), ds / "data" / "chunk-000" / "file-001.parquet")
    ep_path = ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    eps = pq.read_table(ep_path).to_pydict()
    eps["data/file_index"] = [0, 0, 1, 1]
    pq.write_table(pa.table(eps), ep_path)
    write_stats_record(ds, [0, 1, 2], "train", "test", None, {})
    r = check_dataset(ds, ExpectedSchema(fps=20))
    assert r.passed and r.metrics["stats_record_duplicate_paths"] == [] and len(_load_record(ds)["data_files"]) == 2
    inv = {d["path"]: d for d in _load_record(ds)["data_files"]}
    assert inv["data/chunk-000/file-000.parquet"]["rows_contributing"] == 20 and inv["data/chunk-000/file-001.parquet"]["rows_contributing"] == 10
