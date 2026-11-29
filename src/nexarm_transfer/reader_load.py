"""Load a rehearsal dataset with the LOCKED vendored LeRobot reader and cross-check what it returns against the capture trace
and the segment policy (M3, round 26; supervisor round 25 / codex_to_claude_025 item 3-4). Offline, read-only, no hub access.

Checks (fail-closed, all rows):
  * reader_loads: LeRobotDataset(root=...) constructs from the local files only (no download), len == data rows, episodes == segments
  * indices_and_timestamps: episode_index / frame_index / index of every item equal the data row; timestamp == frame_index / fps
  * images_decoded_pixel_exact: every image feature comes back as a (3, H, W) float32 tensor in [0, 1] whose uint8 round-trip equals
    the PNG the trace points to (the HF Image struct is what the reader decodes; the on-disk PNG is the trace's reference)
  * state_matches: observation.state equals the data row (the row bound to its follower samples by the trace)
  * action_chunks_within_segment: with delta_timestamps action = [0..chunk-1]/fps, the returned chunk equals the data actions of the
    rows the reader is documented to use (clamped to the episode = segment), the is_pad mask marks exactly the positions past the
    segment end, and no value comes from another segment (checked by recomputing the clamped source rows from segments.json)
  * task_string: item['task'] equals the dataset task
The report records the command, versions, counts and a small sample. This is a load/compatibility check of SYNTHETIC data: it does
not make the data training-ready and it does not touch hardware.
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
VENDOR_SRC = REPO_ROOT / "vendor" / "lerobot-nexarm" / "src"


def _ensure_lerobot():
    try:
        import lerobot  # noqa: F401
    except Exception:  # noqa: BLE001
        if VENDOR_SRC.exists():
            sys.path.insert(0, str(VENDOR_SRC))
    import lerobot
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return lerobot, LeRobotDataset


def environment() -> dict[str, Any]:
    import PIL
    import pyarrow

    try:
        import datasets as hf_datasets
        hfv = hf_datasets.__version__
    except Exception:  # noqa: BLE001
        hfv = None
    try:
        import torch
        tv = torch.__version__
    except Exception:  # noqa: BLE001
        tv = None
    lerobot, _ = _ensure_lerobot()
    man = None
    try:
        man = json.loads((REPO_ROOT / "references" / "source_manifest.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    return {"python": platform.python_version(), "lerobot_path": str(Path(lerobot.__file__).resolve()), "lerobot_version": getattr(lerobot, "__version__", None),
            "source_manifest_present": man is not None, "datasets": hfv, "torch": tv, "pyarrow": pyarrow.__version__, "pillow": PIL.__version__, "numpy": np.__version__}


def reader_load_check(root: str | Path, chunk: int = 10, repo_id: str = "local/nexarm_synthetic_rehearsal", max_items: int | None = None) -> dict[str, Any]:
    """Run the locked reader over the dataset at `root` and cross-check every item. Returns a JSON-serialisable report."""
    import pyarrow.parquet as pq

    from .bundle_recorder import SEGMENTS_REL_PATH, TRACE_REL_PATH, derive_segments, load_png, validate_segmentation_policy

    root = Path(root)
    rep: dict[str, Any] = {"root": str(root), "chunk": chunk, "repo_id": repo_id, "checks": {}, "metrics": {}, "problems": {}, "environment": environment(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    checks, metrics, problems = rep["checks"], rep["metrics"], rep["problems"]
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = int(info["fps"])
    reh = info.get("nexarm_rehearsal") or {}
    role_to_key = reh.get("camera_role_to_feature") or {}
    key_to_role = {v: k for k, v in role_to_key.items()}
    image_keys = sorted(role_to_key.values())
    tr = pq.read_table(root / TRACE_REL_PATH).to_pydict()
    segs = json.loads((root / SEGMENTS_REL_PATH).read_text(encoding="utf-8"))["segments"]
    seg_by_ep = {s["lerobot_episode"]: s for s in segs}
    # FR26-01: the reader stage never trusts the segments definition on its own - the declared policy must be valid and the
    # segments must be exactly what that policy derives from the trace's own tick times
    pol = reh.get("segmentation") or {}
    policy_problems = validate_segmentation_policy(fps, pol.get("period_s"), pol.get("segment_gap_tol_s"), pol.get("tick_jitter_tol_s"))
    checks["segment_policy_valid"] = not policy_problems
    if policy_problems:
        problems["segment_policy_valid"] = policy_problems
    seg_match_problems: list[str] = []
    if not policy_problems:
        by_cap: dict[int, list[tuple[int, float]]] = {}
        for i in range(len(tr["index"])):
            by_cap.setdefault(int(tr["capture_episode_index"][i]), []).append((int(tr["capture_row_index"][i]), float(tr["tick_now_s"][i])))
        for ce, rows_ in sorted(by_cap.items()):
            rows_.sort()
            derived = [[rows_[a][0], rows_[b - 1][0] + 1] for a, b, _ in derive_segments([t_ for _, t_ in rows_], pol["period_s"], pol["segment_gap_tol_s"], pol["tick_jitter_tol_s"])]
            declared = [list(s_.get("capture_rows", [])) for s_ in sorted(segs, key=lambda s_: (s_.get("capture_episode", -1), s_.get("segment_index", -1))) if s_.get("capture_episode") == ce]
            if derived != declared:
                seg_match_problems.append(f"capture_episode{ce}:derived={derived},declared={declared}")
    checks["segments_match_policy"] = not policy_problems and not seg_match_problems
    if seg_match_problems:
        problems["segments_match_policy"] = seg_match_problems[:10]
    # FR26-02: resolve the expected task text per row from meta/tasks.parquet and the single declared rehearsal task
    declared_task = reh.get("task")
    task_table: dict[int, str] = {}
    try:
        tt = pq.read_table(root / "meta" / "tasks.parquet")
        names_col = "task" if "task" in tt.column_names else ("__index_level_0__" if "__index_level_0__" in tt.column_names else None)
        idx_col = tt.column("task_index").to_pylist() if "task_index" in tt.column_names else list(range(tt.num_rows))
        if names_col is not None:
            task_table = {int(ti_): name_ for ti_, name_ in zip(idx_col, tt.column(names_col).to_pylist())}
    except Exception as e:  # noqa: BLE001
        problems["task_table"] = f"{type(e).__name__}: {e}"
    checks["task_declaration_consistent"] = isinstance(declared_task, str) and bool(declared_task.strip()) and list(task_table.values()) == [declared_task]
    if not checks["task_declaration_consistent"]:
        problems["task_declaration_consistent"] = f"declared={declared_task!r}, table={task_table!r}"
    data = {}
    for f in sorted((root / "data").rglob("*.parquet")):
        d = pq.read_table(f).to_pydict()
        for i in range(len(d["index"])):
            data[int(d["index"][i])] = {"ep": int(d["episode_index"][i]), "frame": int(d["frame_index"][i]), "state": d["observation.state"][i], "action": d["action"][i], "ts": float(d["timestamp"][i])}
    trace_by_index = {int(tr["index"][i]): i for i in range(len(tr["index"]))}
    _, LeRobotDataset = _ensure_lerobot()
    t0 = time.perf_counter()
    try:
        ds = LeRobotDataset(repo_id, root=root, delta_timestamps={"action": [i / fps for i in range(chunk)]}, download_videos=False)
        checks["reader_loads"] = True
    except Exception as e:  # noqa: BLE001
        checks["reader_loads"] = False
        problems["reader_loads"] = f"{type(e).__name__}: {e}"
        rep["passed"] = False
        return rep
    metrics["construct_seconds"] = round(time.perf_counter() - t0, 3)
    n = len(ds)
    checks["length_matches_data_rows"] = n == len(data)
    checks["episodes_match_segments"] = ds.meta.total_episodes == len(segs) and ds.num_episodes == len(segs)
    metrics["num_frames"] = n
    metrics["num_episodes"] = ds.meta.total_episodes
    metrics["camera_keys_from_reader"] = sorted(ds.meta.camera_keys)
    metrics["image_keys_checked"] = image_keys
    idx_problems: list[str] = []
    img_problems: list[str] = []
    st_problems: list[str] = []
    ac_problems: list[str] = []
    task_problems: list[str] = []
    images_checked = 0
    chunks_checked = 0
    padded_positions = 0
    sample = None
    limit = n if max_items is None else min(n, max_items)
    t1 = time.perf_counter()
    for i in range(limit):
        try:
            item = ds[i]
        except Exception as e:  # noqa: BLE001
            problems["item_access"] = f"item{i}: {type(e).__name__}: {str(e)[:200]}"
            break
        abs_idx = int(item["index"].item())
        row = data.get(abs_idx)
        if row is None:
            idx_problems.append(f"item{i}:index_not_in_data:{abs_idx}")
            continue
        ep, frame = int(item["episode_index"].item()), int(item["frame_index"].item())
        if ep != row["ep"] or frame != row["frame"]:
            idx_problems.append(f"item{i}:episode_or_frame_mismatch:{ep},{frame}!={row['ep']},{row['frame']}")
        ts = float(item["timestamp"].item())
        if abs(ts - frame / fps) > 1e-4 or abs(ts - row["ts"]) > 1e-6:
            idx_problems.append(f"item{i}:timestamp_mismatch:{ts}!={frame / fps}")
        st = item["observation.state"]
        if tuple(st.shape) != (len(row["state"]),) or not np.allclose(st.numpy().astype(np.float64), np.asarray(row["state"], dtype=np.float64), rtol=0, atol=0):
            st_problems.append(f"item{i}:state_mismatch")
        ti = trace_by_index.get(abs_idx)
        cams = json.loads(tr["cameras_json"][ti]) if ti is not None else {}
        for key in image_keys:
            t = item.get(key)
            try:
                import torch
                ok_t = isinstance(t, torch.Tensor) and t.dtype == torch.float32 and t.ndim == 3 and t.shape[0] == 3 and float(t.min()) >= 0.0 and float(t.max()) <= 1.0
            except Exception:  # noqa: BLE001
                ok_t = False
            if not ok_t:
                img_problems.append(f"item{i}:{key}:not_a_chw_float_tensor_in_unit_range:{type(t).__name__}{getattr(t, 'shape', '')}")
                continue
            back = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            role = key_to_role.get(key)
            rel = (cams.get(role) or {}).get("image_path") if role else None
            if not rel:
                img_problems.append(f"item{i}:{key}:trace_image_path_missing")
                continue
            ref = load_png(root / rel)
            if back.shape != ref.shape or not np.array_equal(back, ref):
                img_problems.append(f"item{i}:{key}:pixels_differ_from_trace_png:{rel}")
            else:
                images_checked += 1
        sgm = seg_by_ep.get(ep)
        if sgm is None:
            ac_problems.append(f"item{i}:no_segment_for_episode:{ep}")
        else:
            a = item["action"]
            pad = item.get("action_is_pad")
            ep_start, ep_end = int(sgm["row_from"]), int(sgm["row_to"])
            expected_src = [max(ep_start, min(ep_end - 1, abs_idx + j)) for j in range(chunk)]
            expected_pad = [(abs_idx + j >= ep_end) for j in range(chunk)]
            if tuple(a.shape) != (chunk, len(row["action"])):
                ac_problems.append(f"item{i}:action_chunk_shape:{tuple(a.shape)}")
            elif pad is None or [bool(x) for x in pad.tolist()] != expected_pad:
                ac_problems.append(f"item{i}:action_is_pad_mismatch:{None if pad is None else pad.tolist()}!={expected_pad}")
            else:
                exp = np.asarray([data[s]["action"] for s in expected_src], dtype=np.float64)
                if not np.array_equal(a.numpy().astype(np.float64), exp):
                    ac_problems.append(f"item{i}:action_values_not_from_clamped_segment_rows")
                else:
                    if any(data[s]["ep"] != ep for s in expected_src):
                        ac_problems.append(f"item{i}:source_row_outside_segment")
                    chunks_checked += 1
                    padded_positions += sum(expected_pad)
        got_task = item.get("task")
        ti_row = int(item["task_index"].item()) if "task_index" in item else None
        expected_task = task_table.get(ti_row)
        if not isinstance(got_task, str) or not got_task.strip():
            task_problems.append(f"item{i}:task_not_a_nonempty_string:{got_task!r}")
        elif expected_task is None:
            task_problems.append(f"item{i}:task_index_unresolved:{ti_row!r}")
        elif got_task != expected_task:
            task_problems.append(f"item{i}:task_text_disagrees_with_task_table:{got_task!r}!={expected_task!r}")
        elif isinstance(declared_task, str) and got_task != declared_task:
            task_problems.append(f"item{i}:task_text_disagrees_with_declaration:{got_task!r}!={declared_task!r}")
        if sample is None:
            sample = {"index": abs_idx, "episode_index": ep, "frame_index": frame, "timestamp": ts, "state_first3": [round(float(x), 3) for x in st[:3].tolist()],
                      "action_chunk_shape": list(item["action"].shape), "action_is_pad": [bool(x) for x in item["action_is_pad"].tolist()],
                      "images": {key: list(item[key].shape) for key in image_keys}, "task": item.get("task")}
    metrics["iterate_seconds"] = round(time.perf_counter() - t1, 3)
    metrics["items_checked"] = limit
    metrics["images_checked_pixel_exact"] = images_checked
    metrics["action_chunks_checked"] = chunks_checked
    metrics["padded_chunk_positions"] = padded_positions
    checks["items_accessible"] = "item_access" not in problems
    checks["indices_and_timestamps"] = not idx_problems and limit > 0
    checks["images_decoded_pixel_exact"] = not img_problems and images_checked == limit * len(image_keys) and limit > 0
    checks["state_matches"] = not st_problems and limit > 0
    checks["action_chunks_within_segment"] = not ac_problems and chunks_checked == limit and limit > 0
    checks["task_string"] = not task_problems and limit > 0
    # at least one chunk must have been clamped at a segment end (otherwise the boundary behaviour was not exercised)
    checks["segment_boundary_exercised"] = padded_positions > 0
    for k, v in (("indices_and_timestamps", idx_problems), ("images_decoded_pixel_exact", img_problems), ("state_matches", st_problems), ("action_chunks_within_segment", ac_problems), ("task_string", task_problems)):
        if v:
            problems[k] = v[:10]
    rep["sample_item"] = sample
    rep["passed"] = all(checks.values())
    return rep
