"""Synthetic rehearsal of the capture -> dataset chain (M3, supervisor round 22 next_offline_scope). OFFLINE, FAKE SOURCES ONLY.

`EpisodeRecorder` takes `CaptureManager.select_for_tick()` bundles plus the state/action vectors of the same tick and writes
a LeRobot-v3-style dataset (meta/info.json, meta/tasks.parquet, meta/episodes/**.parquet, data/**.parquet, meta/stats.json
train-only, meta/nexarm_splits.json, meta/nexarm_stats_record.json last) together with a CAPTURE TRACE that binds every
written row to the bundle it came from:

  * a bundle is accepted ONLY when `bundle["complete"] is True`, its session is the episode's session and its owned-clock
    time advances; everything else is REJECTED with reasons and never becomes a row (meta/nexarm_capture_rejections.json
    keeps offered / accepted / rejected per episode),
  * meta/nexarm_capture_trace.parquet has one row per written data row: episode_index, frame_index, index, session_id,
    tick_now_s, state_sample_time_s, complete, row_sha256 (sha256 of the exact state/action lists written) and, per camera
    role, identity / seq / host_monotonic_s / device_time_s / time_provenance / queue_isolation / age_s of the selected frame,
  * one capture session per episode: meta/nexarm_splits.json maps every episode to "capture_session_<id>". Session ids are
    unique only within ONE CaptureManager: a rehearsal must drive all episodes from the same manager (close_all / open_all
    between episodes); two managers both starting at session 1 would make distinct sessions look identical.
  * the rejection ledger is the recorder's own account; a ledger rewritten to claim "nothing rejected" is arithmetically
    consistent and cannot be refuted from the dataset alone (the owned-clock gaps in the trace show stalls but not rejections).

What is NOT stored: images. The fake sources carry no pixels; camera features are declared in meta/info.json for the schema
only and `info["nexarm_rehearsal"]["images_stored"] is False` says so explicitly. No video files exist, the checker decodes
none, and this module must not be read as a real exporter: it rehearses the acceptance gate and the row provenance chain.

`verify_capture_trace()` (called by dataset_check) checks the chain fail-closed: trace rows <-> data rows one-to-one, row
hashes recomputed from the data, every traced bundle complete, session per episode equal to nexarm_splits, tick times
increasing, every required camera role present with a finite age within the declared max_age, and the rejection ledger
accounting (offered == accepted + rejected, accepted == rows). An absent trace keeps the dataset checks unchanged (layered).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:  # noqa: BLE001  pragma: no cover
    pa = pq = None

from .contracts import dual_arm_feature_names
from .stats_record import compute_statistics, write_stats_record

TRACE_REL_PATH = "meta/nexarm_capture_trace.parquet"
REJECTIONS_REL_PATH = "meta/nexarm_capture_rejections.json"
TRACE_COLUMNS = ("episode_index", "frame_index", "index", "session_id", "tick_now_s", "state_sample_time_s", "complete", "row_sha256", "cameras_json")


def row_sha256(state: list[float], action: list[float]) -> str:
    return hashlib.sha256(json.dumps({"state": list(state), "action": list(action)}, separators=(",", ":")).encode("utf-8")).hexdigest()


def _f32_list(v: Any, n: int) -> list[float] | None:
    try:
        a = np.asarray(v, dtype=np.float64).reshape(-1)
    except Exception:  # noqa: BLE001
        return None
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        return None
    return a.astype(np.float32).astype(np.float64).tolist()


class EpisodeRecorder:
    """Accepts complete bundles into episodes and writes the dataset + trace. Fake sources only (see module docstring)."""

    def __init__(self, root: Path, fps: int, camera_keys: dict[str, str], traced_roles: tuple[str, ...], max_age_s: float, task: str = "synthetic rehearsal (no task semantics)",
                 joint_names: list[str] | None = None, robot_type: str = "nexarm_dual_synthetic_rehearsal", image_shape: tuple[int, int, int] = (3, 480, 640)):
        if pa is None:  # pragma: no cover
            raise RuntimeError("pyarrow is required")
        self.root = Path(root)
        self.fps = int(fps)
        self.camera_keys = dict(camera_keys)          # role -> feature key (declared in info; no pixels stored)
        self.traced_roles = tuple(traced_roles)       # every role that must be present and complete in an accepted bundle
        self.max_age_s = float(max_age_s)
        self.task = task
        self.names = list(joint_names) if joint_names else dual_arm_feature_names()
        self.n = len(self.names)
        self.robot_type = robot_type
        self.image_shape = tuple(image_shape)
        self.rows: dict[str, list] = {"timestamp": [], "frame_index": [], "episode_index": [], "index": [], "task_index": [], "observation.state": [], "action": []}
        self.trace: dict[str, list] = {c: [] for c in TRACE_COLUMNS}
        self.episodes: list[dict] = []
        self.rejections: dict[str, dict] = {}
        self._ep: dict | None = None
        self._g = 0
        self.finalized = False

    # ------------------------------------------------------------------ episodes
    def start_episode(self) -> int:
        if self._ep is not None:
            raise RuntimeError("end_episode() before start_episode()")
        e = len(self.episodes)
        self._ep = {"episode_index": e, "session_id": None, "frame": 0, "last_now": None, "from": self._g}
        self.rejections[str(e)] = {"offered": 0, "accepted": 0, "rejected": []}
        return e

    def record_tick(self, bundle: dict, state: Any, action: Any, state_sample_time_s: float | None = None) -> tuple[bool, list[str]]:
        """Offer one tick. Returns (accepted, reasons). Only a complete bundle of the episode's session with an advancing clock,
        together with finite n-dim state/action, becomes a row; every rejection is recorded with its reasons."""
        if self._ep is None:
            raise RuntimeError("start_episode() first")
        ep = self._ep
        led = self.rejections[str(ep["episode_index"])]
        led["offered"] += 1
        reasons: list[str] = []
        if not isinstance(bundle, dict):
            reasons.append("bundle_not_a_dict")
            bundle = {}
        if bundle.get("complete") is not True:
            reasons.append("bundle_incomplete")
        srcs = bundle.get("sources") if isinstance(bundle.get("sources"), dict) else {}
        for role in self.traced_roles:
            ent = srcs.get(role)
            if not isinstance(ent, dict) or ent.get("frame") is None:
                reasons.append(f"missing_frame:{role}:{(ent or {}).get('reason', 'absent') if isinstance(ent, dict) else 'absent'}")
            elif ent.get("reason"):
                reasons.append(f"flagged_frame:{role}:{ent['reason']}")
            elif not isinstance(ent.get("age_s"), (int, float)) or not math.isfinite(ent["age_s"]) or ent["age_s"] > self.max_age_s or ent["age_s"] < 0:
                reasons.append(f"age_out_of_range:{role}:{ent.get('age_s')!r}")
        sid = bundle.get("session_id")
        if not isinstance(sid, int) or isinstance(sid, bool):
            reasons.append("session_id_missing")
        elif ep["session_id"] is not None and sid != ep["session_id"]:
            reasons.append(f"session_changed_mid_episode:{ep['session_id']}->{sid}")
        now = bundle.get("now_s")
        if not isinstance(now, (int, float)) or not math.isfinite(now):
            reasons.append("now_s_invalid")
        elif ep["last_now"] is not None and now <= ep["last_now"]:
            reasons.append(f"tick_time_not_advancing:{now}<={ep['last_now']}")
        st, ac = _f32_list(state, self.n), _f32_list(action, self.n)
        if st is None:
            reasons.append("state_invalid")
        if ac is None:
            reasons.append("action_invalid")
        if state_sample_time_s is not None and (not isinstance(state_sample_time_s, (int, float)) or not math.isfinite(state_sample_time_s)):
            reasons.append("state_sample_time_invalid")
        if reasons:
            led["rejected"].append({"tick_now_s": now if isinstance(now, (int, float)) else None, "session_id": sid if isinstance(sid, int) else None, "reasons": reasons})
            return False, reasons
        # ---- accepted: the row and its trace entry are written together
        if ep["session_id"] is None:
            ep["session_id"] = sid
        fi = ep["frame"]
        self.rows["timestamp"].append(fi / self.fps)
        self.rows["frame_index"].append(fi)
        self.rows["episode_index"].append(ep["episode_index"])
        self.rows["index"].append(self._g)
        self.rows["task_index"].append(0)
        self.rows["observation.state"].append(st)
        self.rows["action"].append(ac)
        cams = {}
        for role in self.traced_roles:
            fr = srcs[role]["frame"]
            cams[role] = {"identity": fr.identity, "seq": int(fr.seq), "host_monotonic_s": float(fr.host_monotonic_s), "device_time_s": None if fr.device_time_s is None else float(fr.device_time_s),
                          "time_provenance": fr.time_provenance, "queue_isolation": fr.queue_isolation, "age_s": float(srcs[role]["age_s"]), "sync_group": srcs[role].get("sync_group")}
        t = self.trace
        t["episode_index"].append(ep["episode_index"]); t["frame_index"].append(fi); t["index"].append(self._g); t["session_id"].append(sid)
        t["tick_now_s"].append(float(now)); t["state_sample_time_s"].append(None if state_sample_time_s is None else float(state_sample_time_s)); t["complete"].append(True)
        t["row_sha256"].append(row_sha256(st, ac)); t["cameras_json"].append(json.dumps(cams, sort_keys=True))
        ep["frame"] += 1
        ep["last_now"] = float(now)
        self._g += 1
        led["accepted"] += 1
        return True, []

    def end_episode(self) -> dict:
        if self._ep is None:
            raise RuntimeError("no open episode")
        ep = self._ep
        if ep["frame"] == 0:
            raise RuntimeError("episode has no accepted rows (every offered tick was rejected); not written")
        rec = {"episode_index": ep["episode_index"], "length": ep["frame"], "dataset_from_index": ep["from"], "dataset_to_index": self._g, "tasks": [self.task], "data/chunk_index": 0, "data/file_index": 0, "session_id": ep["session_id"]}
        self.episodes.append(rec)
        self._ep = None
        return rec

    # ------------------------------------------------------------------ output
    def finalize(self, train_episodes: list[int], generator_name: str = "nexarm_transfer.bundle_recorder.EpisodeRecorder", parameters: dict | None = None) -> Path:
        if self._ep is not None:
            raise RuntimeError("end_episode() before finalize()")
        if not self.episodes:
            raise RuntimeError("no episodes")
        n_ep = len(self.episodes)
        train = sorted(int(e) for e in train_episodes)
        if not train or any(e < 0 or e >= n_ep for e in train):
            raise ValueError("train_episodes must be a non-empty subset of the written episodes")
        val = [e for e in range(n_ep) if e not in train]
        if any(train[i] + 1 != train[i + 1] for i in range(len(train) - 1)) or train[0] != 0:
            raise ValueError("train episodes must be the leading contiguous range 0..k-1 (LeRobot split ranges)")
        root = self.root
        (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
        (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        feats = {"observation.state": {"dtype": "float32", "shape": [self.n], "names": self.names}, "action": {"dtype": "float32", "shape": [self.n], "names": self.names},
                 **{key: {"dtype": "video", "shape": list(self.image_shape), "names": ["channels", "height", "width"]} for key in self.camera_keys.values()},
                 "timestamp": {"dtype": "float32", "shape": [1]}, "frame_index": {"dtype": "int64", "shape": [1]}, "episode_index": {"dtype": "int64", "shape": [1]}, "index": {"dtype": "int64", "shape": [1]}, "task_index": {"dtype": "int64", "shape": [1]}}
        info = {"codebase_version": "v3.0", "robot_type": self.robot_type, "fps": self.fps, "total_episodes": n_ep, "total_frames": self._g, "total_tasks": 1, "chunks_size": 1000,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "splits": {"train": f"0:{len(train)}", "val": f"{len(train)}:{n_ep}"} if val else {"train": f"0:{n_ep}"}, "features": feats,
                "nexarm_rehearsal": {"synthetic": True, "image_sources": "FakeFrameSource bundles (no pixels)", "images_stored": False, "video_files": "none: camera features declared for schema only",
                                     "camera_roles_traced": list(self.traced_roles), "camera_role_to_feature": self.camera_keys, "max_age_s": self.max_age_s,
                                     "acceptance_gate": "bundle.complete is True AND every traced role has an unflagged frame within max_age AND one session per episode AND tick time advancing AND finite n-dim state/action",
                                     "trace": TRACE_REL_PATH, "rejections": REJECTIONS_REL_PATH}}
        (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
        pq.write_table(pa.table({"task": [self.task], "task_index": [0]}), root / "meta" / "tasks.parquet")
        eps = {k: [e[k] for e in self.episodes] for k in ("episode_index", "length", "dataset_from_index", "dataset_to_index", "tasks", "data/chunk_index", "data/file_index")}
        pq.write_table(pa.table(eps), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        pq.write_table(pa.table(self.rows), root / "data" / "chunk-000" / "file-000.parquet")
        (root / "meta" / "nexarm_splits.json").write_text(json.dumps({"sessions": {str(e["episode_index"]): f"capture_session_{e['session_id']}" for e in self.episodes},
                                                                      "note": "episode -> CaptureManager session (one session per episode, enforced by the recorder); splits must not cut a session"}), encoding="utf-8")
        stats, _ = compute_statistics(root, train, ["observation.state", "action"])
        (root / "meta" / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
        pq.write_table(pa.table(self.trace, schema=pa.schema([("episode_index", pa.int64()), ("frame_index", pa.int64()), ("index", pa.int64()), ("session_id", pa.int64()), ("tick_now_s", pa.float64()),
                                                             ("state_sample_time_s", pa.float64()), ("complete", pa.bool_()), ("row_sha256", pa.string()), ("cameras_json", pa.string())])), root / TRACE_REL_PATH)
        (root / REJECTIONS_REL_PATH).write_text(json.dumps(self.rejections, indent=1), encoding="utf-8")
        write_stats_record(root, train, "train", generator_name, Path(__file__), {"fps": self.fps, "episodes": n_ep, "train": train, "synthetic": True, "images_stored": False, **(parameters or {})})
        self.finalized = True
        return root


def verify_capture_trace(root: Path, required_roles: tuple[str, ...] | None = None) -> tuple[dict[str, bool], dict[str, Any]]:
    """Fail-closed verification of the row provenance chain (see module docstring). Layered: no trace -> no checks, metrics only."""
    root = Path(root)
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}
    tp = root / TRACE_REL_PATH
    if not tp.exists():
        metrics["capture_trace"] = "absent"
        return checks, metrics
    metrics["capture_trace"] = "present"
    try:
        tr = pq.read_table(tp).to_pydict()
        assert all(c in tr for c in TRACE_COLUMNS)
        checks["capture_trace_readable"] = True
    except Exception as e:  # noqa: BLE001
        checks["capture_trace_readable"] = False
        metrics["capture_trace_error"] = f"{type(e).__name__}: {e}"
        return checks, metrics
    try:
        info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        info = {}
    reh = info.get("nexarm_rehearsal") if isinstance(info.get("nexarm_rehearsal"), dict) else {}
    roles = tuple(required_roles) if required_roles else tuple(reh.get("camera_roles_traced") or [])
    max_age = reh.get("max_age_s") if isinstance(reh.get("max_age_s"), (int, float)) else None
    checks["capture_trace_declared_in_info"] = bool(roles) and max_age is not None and reh.get("images_stored") is False
    # data rows
    files = sorted((root / "data").rglob("*.parquet"))
    data: dict[tuple[int, int, int], dict] = {}
    dup_data = 0
    for f in files:
        d = pq.read_table(f).to_pydict()
        for i in range(len(d["index"])):
            key = (int(d["episode_index"][i]), int(d["frame_index"][i]), int(d["index"][i]))
            if key in data:
                dup_data += 1
            data[key] = {"state": d["observation.state"][i], "action": d["action"][i]}
    n_tr = len(tr["index"])
    tkeys = [(int(tr["episode_index"][i]), int(tr["frame_index"][i]), int(tr["index"][i])) for i in range(n_tr)]
    checks["capture_trace_rows_one_to_one"] = dup_data == 0 and len(set(tkeys)) == n_tr and set(tkeys) == set(data) and n_tr > 0
    metrics["capture_trace_rows"] = {"trace": n_tr, "data": len(data), "trace_only": len(set(tkeys) - set(data)), "data_only": len(set(data) - set(tkeys))}
    # row hashes
    bad_hash = [k for i, k in enumerate(tkeys) if k in data and row_sha256(data[k]["state"], data[k]["action"]) != tr["row_sha256"][i]]
    checks["capture_trace_row_hash_matches"] = not bad_hash and checks["capture_trace_rows_one_to_one"]
    metrics["capture_trace_row_hash_mismatches"] = bad_hash[:10]
    # completeness flags
    checks["capture_trace_all_complete"] = n_tr > 0 and all(v is True for v in tr["complete"])
    # one session per episode, equal to nexarm_splits
    try:
        sess = json.loads((root / "meta" / "nexarm_splits.json").read_text(encoding="utf-8")).get("sessions", {})
    except Exception:  # noqa: BLE001
        sess = {}
    by_ep: dict[int, set[int]] = {}
    for i in range(n_tr):
        by_ep.setdefault(int(tr["episode_index"][i]), set()).add(int(tr["session_id"][i]))
    sess_ok = bool(by_ep) and all(len(s) == 1 for s in by_ep.values()) and all(sess.get(str(e)) == f"capture_session_{next(iter(s))}" for e, s in by_ep.items())
    checks["capture_trace_session_per_episode_matches_splits"] = sess_ok
    metrics["capture_trace_sessions"] = {str(e): sorted(s) for e, s in by_ep.items()}
    # tick times increase within an episode (in trace order)
    inc = True
    last: dict[int, float] = {}
    for i in range(n_tr):
        e, t = int(tr["episode_index"][i]), tr["tick_now_s"][i]
        if t is None or not math.isfinite(t) or (e in last and t <= last[e]):
            inc = False
        last[e] = t if t is not None else float("nan")
    checks["capture_trace_tick_times_increasing"] = inc and n_tr > 0
    # cameras: every required role present with identity, int seq, finite stamp, finite age in [0, max_age]
    cam_problems: list[str] = []
    for i in range(n_tr):
        try:
            cams = json.loads(tr["cameras_json"][i])
        except Exception:  # noqa: BLE001
            cam_problems.append(f"row{i}:cameras_json_unreadable")
            continue
        for role in roles:
            c = cams.get(role)
            if not isinstance(c, dict):
                cam_problems.append(f"row{i}:{role}:missing")
                continue
            if not isinstance(c.get("identity"), str) or not c["identity"] or not isinstance(c.get("seq"), int) or not isinstance(c.get("host_monotonic_s"), (int, float)) or not math.isfinite(c["host_monotonic_s"]):
                cam_problems.append(f"row{i}:{role}:malformed")
            age = c.get("age_s")
            if not isinstance(age, (int, float)) or not math.isfinite(age) or age < 0 or (max_age is not None and age > max_age):
                cam_problems.append(f"row{i}:{role}:age_out_of_range:{age!r}")
            if c.get("queue_isolation") != "verified":
                cam_problems.append(f"row{i}:{role}:queue_isolation:{c.get('queue_isolation')!r}")
    checks["capture_trace_cameras_recorded"] = not cam_problems and bool(roles)
    metrics["capture_trace_camera_problems"] = cam_problems[:10]
    # rejection ledger
    try:
        led = json.loads((root / REJECTIONS_REL_PATH).read_text(encoding="utf-8"))
        assert isinstance(led, dict)
    except Exception:  # noqa: BLE001
        led = None
    rows_per_ep: dict[str, int] = {}
    for k in tkeys:
        rows_per_ep[str(k[0])] = rows_per_ep.get(str(k[0]), 0) + 1
    led_ok = isinstance(led, dict) and set(led) >= set(rows_per_ep)
    n_rej = 0
    if led_ok:
        for e, l in led.items():
            if not isinstance(l, dict) or not isinstance(l.get("rejected"), list) or not isinstance(l.get("offered"), int) or not isinstance(l.get("accepted"), int):
                led_ok = False
                break
            n_rej += len(l["rejected"])
            if l["accepted"] != rows_per_ep.get(e, 0) or l["offered"] != l["accepted"] + len(l["rejected"]) or any(not isinstance(r, dict) or not r.get("reasons") for r in l["rejected"]):
                led_ok = False
    checks["capture_trace_rejections_accounted"] = bool(led_ok)
    metrics["capture_trace_rejections"] = {"episodes": len(led) if isinstance(led, dict) else None, "rejected_ticks": n_rej, "accepted_rows": n_tr}
    return checks, metrics
