"""Synthetic LeRobot-v3-style dataset writer (tests and offline rehearsal of the M3 tools). SYNTHETIC: no robot semantics.

Writes meta/info.json, meta/tasks.parquet, meta/episodes/chunk-000/file-000.parquet, data/chunk-000/file-000.parquet,
meta/stats.json (train-only by default), meta/nexarm_splits.json (episode -> capture session) and, by default, the statistics
generation record meta/nexarm_stats_record.json (binds stats.json to the split, the data files, the keys and this generator;
written HONESTLY from what was actually used, so `stats_from="all"` records all episodes and the checker then reports the
split mismatch). `mutate(ctx)` lets a test inject faults before the files are written. `record=False` writes no record.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import dual_arm_feature_names
from .stats_record import write_stats_record

CAMERA_KEYS = ("observation.images.zed_left", "observation.images.wrist_left", "observation.images.wrist_right")


def write_synthetic_v3_dataset(root: Path, n_ep: int = 4, length: int = 10, fps: int = 20, train: Sequence[int] = (0, 1, 2), sessions: dict | None = None,
                               stats_from: str = "train", mutate: Callable[[dict], None] | None = None, seed: int = 0, record: bool = True) -> Path:
    names = dual_arm_feature_names()
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    sessions = sessions or {e: ("S1" if e in train else "S2") for e in range(n_ep)}
    rows = {"timestamp": [], "frame_index": [], "episode_index": [], "index": [], "task_index": [], "observation.state": [], "action": []}
    eps = {"episode_index": [], "length": [], "dataset_from_index": [], "dataset_to_index": [], "tasks": [], "data/chunk_index": [], "data/file_index": []}
    g = 0
    for e in range(n_ep):
        base = rng.uniform(800, 3200, size=12)
        drift = rng.normal(0, 3, size=12)
        for i in range(length):
            rows["timestamp"].append(i / fps)
            rows["frame_index"].append(i)
            rows["episode_index"].append(e)
            rows["index"].append(g)
            rows["task_index"].append(0)
            s = base + drift * i + rng.normal(0, 20, 12)
            rows["observation.state"].append(s.astype(np.float32).tolist())
            rows["action"].append((s + rng.normal(0, 25, 12)).astype(np.float32).tolist())
            g += 1
        eps["episode_index"].append(e)
        eps["length"].append(length)
        eps["dataset_from_index"].append(e * length)
        eps["dataset_to_index"].append((e + 1) * length)
        eps["tasks"].append(["pick the cube"])
        eps["data/chunk_index"].append(0)
        eps["data/file_index"].append(0)
    val = [e for e in range(n_ep) if e not in train]
    info = {
        "codebase_version": "v3.0", "robot_type": "nexarm_dual_synthetic", "fps": fps, "total_episodes": n_ep, "total_frames": n_ep * length, "total_tasks": 1,
        "chunks_size": 1000, "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "splits": {"train": f"0:{len(train)}", "val": f"{len(train)}:{n_ep}"} if val else {"train": f"0:{n_ep}"},
        "features": {
            "observation.state": {"dtype": "float32", "shape": [12], "names": names}, "action": {"dtype": "float32", "shape": [12], "names": names},
            **{k: {"dtype": "video", "shape": [3, 480, 640], "names": ["channels", "height", "width"]} for k in CAMERA_KEYS},
            "timestamp": {"dtype": "float32", "shape": [1]}, "frame_index": {"dtype": "int64", "shape": [1]}, "episode_index": {"dtype": "int64", "shape": [1]}, "index": {"dtype": "int64", "shape": [1]}, "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    ctx = {"rows": rows, "eps": eps, "info": info, "stats": None, "splits": {"sessions": {str(e): s for e, s in sessions.items()}, "note": "episode -> capture session; splits must not cut a session"}, "tasks": ["pick the cube"]}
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
    if record:
        used = sorted(int(e) for e in train) if stats_from == "train" else list(range(n_ep))
        write_stats_record(root, used, "train" if stats_from == "train" else "all", "nexarm_transfer.synthetic_dataset.write_synthetic_v3_dataset", Path(__file__),
                           {"n_ep": n_ep, "length": length, "fps": fps, "train": list(train), "stats_from": stats_from, "seed": seed, "synthetic": True})
    return root
