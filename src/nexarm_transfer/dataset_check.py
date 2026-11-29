"""LeRobot v3 dataset schema / timing / split checker (M3, guide section "数据质量检查的交付"). Offline, read-only.

Reads only files (meta/info.json, meta/tasks.parquet, meta/episodes/**.parquet, data/**.parquet, meta/stats.json and the
project's optional meta/nexarm_splits.json) with pyarrow + numpy; it does not import lerobot and does not decode videos.

Typed checks (each id is True/False; metrics are reported separately):
  info / features   codebase v3, fps, observation.state + action dims and joint names (dual-arm 12), camera keys present
  tasks             non-empty task strings, contiguous task_index
  episodes          contiguous episode_index from 0, positive lengths, dataset_from/to_index consistent with lengths
  data              required columns, per-episode frame_index 0..n-1, timestamps start at 0 and step 1/fps (tolerance),
                    global index contiguous, episode_index / task_index consistent, state/action finite and 12-dim
  stats             meta/stats.json present for state/action; mean/std recomputed from the TRAIN episodes only must match
                    (train-only normalisation); when a validation split exists, all-episode stats must NOT be what was stored
  stats_record      meta/nexarm_stats_record.json (optional): when present, every binding is verified fail-closed on the files
                    present now - declared split episodes == info train split, every data and metadata file present with its
                    sha256 and none unlisted, per-file inventory fields (rows / episodes_present / rows_contributing /
                    contributes) == actual inventory, stats.json sha256, key order/dims/names == info.features and stats.json
                    order, generator declared (module hash verified only when locally resolvable), conventions declared,
                    mean/std/min/max recomputed over the DECLARED episodes == stats.json and count present == contributing
                    rows. This establishes consistency with the declared subset, NOT the historical generation process
                    (another input set with identical statistics cannot be excluded); absent record -> provenance unknown
  capture_trace     meta/nexarm_capture_trace.parquet (optional, synthetic rehearsal): every data row maps one-to-one to a traced
                    COMPLETE CaptureManager bundle (row hash recomputed, one session per episode equal to nexarm_splits, tick
                    times increasing, every traced camera role with a verified frame within max_age, rejection ledger
                    accounting); absent trace -> no capture_trace checks (layered)
  splits            info.splits are episode ranges (never frame ranges), non-overlapping; nexarm_splits.json (optional)
                    assigns every episode to exactly one split and no capture session spans two splits
Metrics: per-joint min/max/mean/std, saturation ratio at the declared raw limits, timestamp step violations, frame counts.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pyarrow.parquet as pq
except Exception:  # noqa: BLE001  pragma: no cover
    pq = None

from .contracts import dual_arm_feature_names
from .bundle_recorder import verify_capture_trace
from .stats_record import verify_stats_record


@dataclass(frozen=True)
class ExpectedSchema:
    fps: int = 20
    state_key: str = "observation.state"
    action_key: str = "action"
    joint_names: tuple[str, ...] = tuple(dual_arm_feature_names())
    camera_keys: tuple[str, ...] = ("observation.images.zed_left", "observation.images.wrist_left", "observation.images.wrist_right")
    raw_limits: tuple[float, float] = (0.0, 4095.0)
    timestamp_tol_s: float = 1e-4
    stats_tol: float = 1e-3
    saturation_warn_ratio: float = 0.02


@dataclass
class CheckReport:
    passed: bool = False
    failures: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"passed": self.passed, "failures": list(self.failures), "checks": dict(self.checks), "metrics": self.metrics, "notes": list(self.notes)}


def _read_parquets(root: Path, sub: str, tag_files: bool = False):
    files = sorted((root / sub).rglob("*.parquet"))
    if not files or pq is None:
        return None, files
    import pyarrow as pa

    tables = []
    for f in files:
        t = pq.read_table(f)
        if tag_files:
            rel = f.relative_to(root / sub).as_posix()
            t = t.append_column("__file__", pa.array([rel] * t.num_rows))
        tables.append(t)
    return pa.concat_tables(tables, promote_options="default"), files


def _finite_list(x: Any, n: int) -> bool:
    return isinstance(x, list) and len(x) == n and all(_isnum(v) for v in x)


def _isnum(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _parse_split_range(v: Any) -> tuple[int, int] | None:
    if isinstance(v, str) and ":" in v:
        a, b = v.split(":", 1)
        try:
            return int(a), int(b)
        except ValueError:
            return None
    return None


def _col(table, name):
    return table.column(name).to_pylist() if table is not None and name in table.column_names else None


def check_dataset(root: str | Path, expected: ExpectedSchema = ExpectedSchema()) -> CheckReport:
    root = Path(root)
    r = CheckReport()
    c, m = r.checks, r.metrics
    n_joints = len(expected.joint_names)

    # ------------------------------------------------------------------ info
    info_path = root / "meta" / "info.json"
    info: dict | None = None
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        r.notes.append(f"info.json unreadable: {type(e).__name__}")
    c["info_present"] = isinstance(info, dict)
    info = info if isinstance(info, dict) else {}
    c["info_codebase_v3"] = isinstance(info.get("codebase_version"), str) and info["codebase_version"].startswith("v3")
    c["info_fps_matches"] = isinstance(info.get("fps"), int) and not isinstance(info.get("fps"), bool) and info.get("fps") == expected.fps
    feats = info.get("features") if isinstance(info.get("features"), dict) else {}
    st_f, ac_f = feats.get(expected.state_key), feats.get(expected.action_key)
    c["state_feature_shape_and_names"] = isinstance(st_f, dict) and list(st_f.get("shape", [])) == [n_joints] and list(st_f.get("names", [])) == list(expected.joint_names) and st_f.get("dtype") in ("float32", "float64")
    c["action_feature_shape_and_names"] = isinstance(ac_f, dict) and list(ac_f.get("shape", [])) == [n_joints] and list(ac_f.get("names", [])) == list(expected.joint_names) and ac_f.get("dtype") in ("float32", "float64")
    cams = {k: feats.get(k) for k in expected.camera_keys}
    c["camera_features_present"] = all(isinstance(v, dict) and v.get("dtype") in ("video", "image") and len(v.get("shape", [])) == 3 for v in cams.values())
    m["camera_features"] = {k: (v.get("dtype"), v.get("shape")) if isinstance(v, dict) else None for k, v in cams.items()}

    # ------------------------------------------------------------------ tasks
    tasks_tbl, _ = _read_parquets(root, "meta") if False else (None, [])
    tasks_path = root / "meta" / "tasks.parquet"
    tasks: list[str] = []
    task_idx: list[int] = []
    if tasks_path.exists() and pq is not None:
        t = pq.read_table(tasks_path)
        if "task" in t.column_names:
            tasks = [str(x) for x in t.column("task").to_pylist()]
        elif "__index_level_0__" in t.column_names:
            tasks = [str(x) for x in t.column("__index_level_0__").to_pylist()]
        task_idx = [int(x) for x in t.column("task_index").to_pylist()] if "task_index" in t.column_names else list(range(len(tasks)))
    c["tasks_present_nonempty"] = len(tasks) > 0 and all(isinstance(s, str) and s.strip() for s in tasks)
    c["task_index_contiguous"] = sorted(task_idx) == list(range(len(task_idx))) and len(task_idx) == len(tasks)
    m["tasks"] = tasks
    task_set = set(tasks)

    # ------------------------------------------------------------------ episodes
    ep_tbl, ep_files = _read_parquets(root, "meta/episodes")
    ep_idx = _col(ep_tbl, "episode_index") or []
    ep_len = _col(ep_tbl, "length") or []
    ep_from = _col(ep_tbl, "dataset_from_index") or []
    ep_to = _col(ep_tbl, "dataset_to_index") or []
    ep_tasks = _col(ep_tbl, "tasks") or []
    n_ep = len(ep_idx)
    # FR26-02: every episode's task list must be non-empty strings that exist in the task table (text, not only indices)
    c["episode_tasks_in_task_table"] = n_ep > 0 and len(ep_tasks) == n_ep and all(isinstance(ts, (list, tuple)) and len(ts) > 0 and all(isinstance(s, str) and s in task_set for s in ts) for ts in ep_tasks)
    m["episode_tasks_unknown"] = sorted({s for ts in ep_tasks if isinstance(ts, (list, tuple)) for s in ts if not isinstance(s, str) or s not in task_set})[:10]
    c["episodes_table_present"] = ep_tbl is not None and n_ep > 0
    c["episode_index_contiguous_from_zero"] = sorted(ep_idx) == list(range(n_ep)) and n_ep > 0
    c["episode_lengths_positive"] = len(ep_len) == n_ep and all(isinstance(v, int) and v > 0 for v in ep_len)
    order = sorted(range(n_ep), key=lambda i: ep_idx[i]) if n_ep else []
    cum, ok_ranges = 0, bool(n_ep) and len(ep_from) == n_ep and len(ep_to) == n_ep
    for i in order:
        if not ok_ranges:
            break
        if ep_from[i] != cum or ep_to[i] != cum + ep_len[i]:
            ok_ranges = False
        cum += ep_len[i]
    c["episode_frame_ranges_consistent"] = ok_ranges
    c["info_total_episodes_matches"] = info.get("total_episodes") == n_ep
    m["episodes"] = {"n": n_ep, "lengths": ep_len}

    # ------------------------------------------------------------------ data
    data_tbl, data_files = _read_parquets(root, "data", tag_files=True)
    required_cols = ["timestamp", "frame_index", "episode_index", "index", "task_index", expected.state_key, expected.action_key]
    have = set(data_tbl.column_names) - {"__file__"} if data_tbl is not None else set()
    c["data_table_present"] = data_tbl is not None and data_tbl.num_rows > 0
    c["data_required_columns"] = all(k in have for k in required_cols)
    n_rows = data_tbl.num_rows if data_tbl is not None else 0
    c["info_total_frames_matches"] = info.get("total_frames") == n_rows and n_rows == sum(ep_len) if ep_len else False
    step_viol, frame_idx_ok, ts_start_ok, ts_monotonic_ok, ep_match_ok, idx_ok, task_ok = 0, True, True, True, True, True, True
    ts_finite_ok, ranges_bound_ok, files_bound_ok = True, True, True
    state = action = None
    per_ep_rows: dict[int, int] = {}
    range_conflicts: list[dict] = []
    if c["data_table_present"] and c["data_required_columns"]:
        ts_raw = data_tbl.column("timestamp").to_pylist()
        ts_finite_ok = all(_isnum(v) for v in ts_raw)
        ts = np.asarray([v if _isnum(v) else np.nan for v in ts_raw], dtype=float)
        fi = np.asarray(data_tbl.column("frame_index").to_pylist())
        ei = np.asarray(data_tbl.column("episode_index").to_pylist())
        gi = np.asarray(data_tbl.column("index").to_pylist())
        ti = np.asarray(data_tbl.column("task_index").to_pylist())
        files_col = data_tbl.column("__file__").to_pylist()
        ep_file = {}
        if "data/chunk_index" in (ep_tbl.column_names if ep_tbl is not None else []) and "data/file_index" in ep_tbl.column_names:
            for i in range(n_ep):
                ep_file[ep_idx[i]] = f"chunk-{int(_col(ep_tbl, 'data/chunk_index')[i]):03d}/file-{int(_col(ep_tbl, 'data/file_index')[i]):03d}.parquet"
        try:
            state = np.asarray(data_tbl.column(expected.state_key).to_pylist(), dtype=float)
            action = np.asarray(data_tbl.column(expected.action_key).to_pylist(), dtype=float)
        except Exception:  # noqa: BLE001
            state = action = None
        idx_ok = bool(np.array_equal(gi, np.arange(n_rows)))
        task_ok = bool(np.all(np.isin(ti, np.asarray(task_idx)))) if task_idx else False
        dt = 1.0 / expected.fps
        for e in np.unique(ei):
            sel = np.where(ei == e)[0]
            per_ep_rows[int(e)] = int(len(sel))
            if int(e) in ep_idx and ep_len[ep_idx.index(int(e))] != len(sel):
                ep_match_ok = False
            f_e, t_e = fi[sel], ts[sel]
            if not np.array_equal(f_e, np.arange(len(sel))):
                frame_idx_ok = False
            if len(t_e) and not (np.isfinite(t_e[0]) and abs(t_e[0]) <= expected.timestamp_tol_s):
                ts_start_ok = False
            d = np.diff(t_e)
            if np.any(~np.isfinite(d)) or np.any(d <= 0):
                ts_monotonic_ok = False
            step_viol += int(np.sum(~(np.abs(d - dt) <= expected.timestamp_tol_s)))
            # FR12-04: the metadata range [from, to) must be exactly the global indices of THESE rows, contiguous and in table order
            if int(e) in ep_idx:
                k = ep_idx.index(int(e))
                want = np.arange(ep_from[k], ep_to[k]) if k < len(ep_from) and k < len(ep_to) else None
                got = gi[sel]
                contiguous_rows = bool(np.array_equal(sel, np.arange(sel[0], sel[0] + len(sel))))
                if want is None or not np.array_equal(got, want) or not contiguous_rows or not np.array_equal(sel, want):
                    ranges_bound_ok = False
                    range_conflicts.append({"episode": int(e), "metadata_range": [ep_from[k], ep_to[k]] if want is not None else None, "row_positions": [int(sel[0]), int(sel[-1]) + 1], "index_values": [int(got[0]), int(got[-1]) + 1] if len(got) else None, "rows_contiguous": contiguous_rows})
                if ep_file and int(e) in ep_file and any(f != ep_file[int(e)] for f in (files_col[i] for i in sel)):
                    files_bound_ok = False
                    range_conflicts.append({"episode": int(e), "declared_file": ep_file[int(e)], "actual_files": sorted({files_col[i] for i in sel})})
        if set(per_ep_rows) != set(ep_idx):
            ep_match_ok = False
    c["global_index_contiguous"] = idx_ok and c["data_table_present"]
    c["timestamps_finite"] = ts_finite_ok and c["data_table_present"]
    c["episode_rows_bound_to_metadata_ranges"] = ranges_bound_ok and c["data_table_present"] and c["episodes_table_present"]
    c["episode_rows_in_declared_file"] = files_bound_ok and c["data_table_present"]
    m["metadata_range_conflicts"] = range_conflicts
    c["frame_index_per_episode"] = frame_idx_ok and c["data_table_present"]
    c["timestamps_start_at_zero"] = ts_start_ok and ts_finite_ok and c["data_table_present"]
    c["timestamps_strictly_increasing"] = ts_monotonic_ok and ts_finite_ok and c["data_table_present"]
    c["timestamp_step_matches_fps"] = step_viol == 0 and ts_finite_ok and c["data_table_present"]
    c["episode_rows_match_lengths"] = ep_match_ok and c["data_table_present"]
    c["task_index_values_known"] = task_ok
    m["timestamp_step_violations"] = step_viol
    m["rows_per_episode"] = per_ep_rows

    # ------------------------------------------------------------------ state / action values
    def arr_checks(name: str, a: np.ndarray | None) -> None:
        okdim = a is not None and a.ndim == 2 and a.shape[1] == n_joints
        c[f"{name}_dim_{n_joints}"] = bool(okdim)
        c[f"{name}_finite"] = bool(okdim and np.all(np.isfinite(a)))
        if okdim and np.all(np.isfinite(a)):
            lo, hi = expected.raw_limits
            sat = ((a <= lo) | (a >= hi)).mean(axis=0)
            m[name] = {"min": a.min(axis=0).round(3).tolist(), "max": a.max(axis=0).round(3).tolist(), "mean": a.mean(axis=0).round(3).tolist(), "std": a.std(axis=0).round(3).tolist(),
                       "saturation_ratio_at_raw_limits": sat.round(4).tolist(), "joints": list(expected.joint_names)}
            c[f"{name}_saturation_below_warn"] = bool(np.all(sat <= expected.saturation_warn_ratio))
        else:
            c[f"{name}_saturation_below_warn"] = False

    arr_checks("state", state)
    arr_checks("action", action)

    # ------------------------------------------------------------------ splits
    splits = info.get("splits") if isinstance(info.get("splits"), dict) else {}
    ranges = {k: _parse_split_range(v) for k, v in splits.items()}
    c["splits_declared"] = bool(ranges) and all(v is not None for v in ranges.values())
    ep_sets = {k: set(range(a, b)) for k, (a, b) in ranges.items() if isinstance((a, b), tuple) and a is not None} if c["splits_declared"] else {}
    all_assigned = set().union(*ep_sets.values()) if ep_sets else set()
    c["splits_are_episode_ranges_non_overlapping"] = c["splits_declared"] and sum(len(s) for s in ep_sets.values()) == len(all_assigned) and all_assigned <= set(range(n_ep)) and all(b <= n_ep for (a, b) in ranges.values())
    c["splits_cover_all_episodes"] = c["splits_declared"] and all_assigned == set(range(n_ep)) and n_ep > 0
    train_eps = ep_sets.get("train", set())
    val_eps = set().union(*(s for k, s in ep_sets.items() if k != "train")) if ep_sets else set()
    sess_path = root / "meta" / "nexarm_splits.json"
    sess: dict = {}
    if sess_path.exists():
        try:
            sess = json.loads(sess_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            sess = {"_unreadable": True}
    if sess and "_unreadable" not in sess:
        sessions = {int(k): str(v) for k, v in (sess.get("sessions") or {}).items()}
        c["sessions_cover_all_episodes"] = set(sessions) == set(range(n_ep)) and n_ep > 0
        by_session: dict[str, set[str]] = {}
        for e, sid in sessions.items():
            split = next((k for k, s in ep_sets.items() if e in s), None)
            by_session.setdefault(sid, set()).add(split or "unassigned")
        leaks = {sid: sorted(s) for sid, s in by_session.items() if len(s) > 1}
        c["no_session_spans_two_splits"] = not leaks and c["sessions_cover_all_episodes"]
        m["session_split_leaks"] = leaks
        m["sessions"] = {sid: sorted(e for e, s in sessions.items() if s == sid) for sid in by_session}
    else:
        c["sessions_cover_all_episodes"] = False
        c["no_session_spans_two_splits"] = False
        r.notes.append("meta/nexarm_splits.json missing or unreadable: session grouping of the split cannot be verified")

    # ------------------------------------------------------------------ stats (train-only normalisation)
    stats_path = root / "meta" / "stats.json"
    stats: dict = {}
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    c["stats_present_for_state_and_action"] = all(isinstance(stats.get(k), dict) and all(isinstance(stats[k].get(s_), list) and len(stats[k][s_]) == n_joints for s_ in ("mean", "std", "min", "max")) for k in (expected.state_key, expected.action_key))
    c["stats_values_finite_and_shaped"] = c["stats_present_for_state_and_action"] and all(
        _finite_list(stats[k][s_], n_joints) for k in (expected.state_key, expected.action_key) for s_ in ("mean", "std", "min", "max")
    ) and all(all(v >= 0 for v in stats[k]["std"]) and all(a <= b for a, b in zip(stats[k]["min"], stats[k]["max"])) for k in (expected.state_key, expected.action_key))
    m["stats_provenance"] = "not_evaluated"
    if c["stats_values_finite_and_shaped"] and state is not None and action is not None and c["data_required_columns"] and train_eps and c["state_finite"] and c["action_finite"]:
        ei = np.asarray(data_tbl.column("episode_index").to_pylist())
        tr = np.isin(ei, np.asarray(sorted(train_eps)))
        diffs = {}
        ambiguous = {}
        for key, a in ((expected.state_key, state), (expected.action_key, action)):
            mu_tr, sd_tr = a[tr].mean(axis=0), a[tr].std(axis=0)
            mu_all, sd_all = a.mean(axis=0), a.std(axis=0)
            stored_mu, stored_sd = np.asarray(stats[key]["mean"], dtype=float), np.asarray(stats[key]["std"], dtype=float)
            diffs[key] = {"train_only_max_abs_diff": float(max(np.abs(stored_mu - mu_tr).max(), np.abs(stored_sd - sd_tr).max())), "all_episodes_max_abs_diff": float(max(np.abs(stored_mu - mu_all).max(), np.abs(stored_sd - sd_all).max()))}
            ambiguous[key] = bool(val_eps) and diffs[key]["all_episodes_max_abs_diff"] <= expected.stats_tol and diffs[key]["train_only_max_abs_diff"] <= expected.stats_tol
        m["stats_vs_recomputed"] = diffs
        numeric = all(d["train_only_max_abs_diff"] <= expected.stats_tol for d in diffs.values())
        all_match = all(d["all_episodes_max_abs_diff"] <= expected.stats_tol for d in diffs.values())
        c["stats_numeric_match_train_only"] = numeric
        # FR12-05 contract: the numeric match against the TRAIN episodes is the pass criterion; provenance is reported, not inferred:
        #   train_only_confirmed  = matches train-only and differs from all-episode statistics
        #   undetermined          = train-only and all-episode statistics coincide (identical values cannot prove the generation process)
        #   all_episodes_detected = matches all-episode statistics but NOT train-only (contamination) -> fails
        if numeric and not all_match:
            m["stats_provenance"] = "train_only_numeric_match_contamination_not_detected"
        elif numeric and all_match:
            m["stats_provenance"] = "undetermined_identical_statistics" if val_eps else "undetermined_no_validation_split"
            r.notes.append("train-only and all-episode statistics coincide within tolerance: the numeric check passes but the provenance of stats.json is UNKNOWN (identical values cannot prove a train-only generation); a stats record would make the declared subset explicit but still not prove the history")
        elif all_match:
            m["stats_provenance"] = "all_episodes_detected"
        else:
            m["stats_provenance"] = "matches_neither"
        c["stats_all_episode_contamination_not_detected"] = m["stats_provenance"] != "all_episodes_detected"
        m["stats_provenance_note"] = "numeric consistency only: a generation record (split episodes, data/stats SHA, key order, generator + parameters) verified by the checker narrows this to consistency with a declared subset of the bound files; it cannot establish the historical generation process; absent record -> unknown"
    else:
        c["stats_numeric_match_train_only"] = False
        c["stats_all_episode_contamination_not_detected"] = False

    # ------------------------------------------------------------------ stats generation record (bound provenance, recomputed)
    rec_checks, rec_metrics = verify_stats_record(root, info, stats, set(train_eps), (expected.state_key, expected.action_key), expected.stats_tol)
    c.update(rec_checks)
    m.update(rec_metrics)
    if rec_metrics.get("stats_record") == "present":
        if all(rec_checks.values()):
            m["stats_provenance"] = "declared_train_subset_recomputed_consistent_history_self_declared"
            m["stats_provenance_note"] = ("meta/nexarm_stats_record.json present: the data/metadata/stats files match the recorded sha256, the per-file inventory matches, "
                                         "the key order matches, and mean/std/min/max/count recomputed over the DECLARED train subset of the bound files equal stats.json. "
                                         "This is consistency of the present files with a self-declared subset; it does NOT establish how stats.json was historically produced "
                                         "(an equivalent input set with identical statistics cannot be excluded) and the generator block is declared, not verified to have run. "
                                         "Not evidence of real-data origin.")
        else:
            failed = [k for k, v in rec_checks.items() if not v]
            m["stats_provenance"] = "record_binding_failed:" + ",".join(failed)
            r.notes.append(f"stats generation record present but its bindings FAIL ({', '.join(failed)}): the record does not describe this dataset")
    else:
        r.notes.append("no meta/nexarm_stats_record.json: stats provenance stays numeric-only (unknown generation process)")

    # ------------------------------------------------------------------ capture trace (synthetic rehearsal: row <-> bundle provenance)
    tr_checks, tr_metrics = verify_capture_trace(root)
    c.update(tr_checks)
    m.update(tr_metrics)
    if tr_metrics.get("capture_trace") == "present":
        r.notes.append("capture trace present: rows are bound to COMPLETE fake-source bundles (synthetic rehearsal; image storage per info.nexarm_rehearsal; no real camera)")
    r.notes.append("videos are not decoded by this checker (schema/timing/split only); run the LeRobot loader for a load test")
    r.failures = [k for k, v in c.items() if not v]
    r.passed = not r.failures
    return r
