"""Synthetic rehearsal of the capture -> dataset chain (M3; supervisor round 22 next_offline_scope, codex_to_claude_022, CLAUDE.md).
OFFLINE. FAKE CAMERAS (FakeFrameSource) AND FAKE ROBOT BUSES (FakeFrameBus) ONLY.

`EpisodeRecorder` takes, per tick, a `CaptureManager.select_for_tick()` bundle, the robot state of the same tick (either two
`GuardedFollower.read_state()` samples - left and right arm - or a plain vector) and the action vector, and writes a
LeRobot-v3-style dataset together with a CAPTURE TRACE that binds every written row to everything it came from:

  * acceptance gate: `bundle["complete"] is True`; every traced camera role has an unflagged, queue-verified frame with
    0 <= age <= max_age; the bundle's session is the episode's single session; the owned-clock tick time advances; the state
    and action vectors are finite and n-dim; when GuardedFollower samples are given they must be usable, all_valid, not late,
    clock_ok, from one issuer/session per arm per episode with strictly increasing seq, sampled at or before the tick and no
    older than max_state_age_s. Anything else is REJECTED with reasons and never becomes a row
    (meta/nexarm_capture_rejections.json keeps offered / accepted / rejected per episode).
  * images: the payload of every camera role that maps to a feature key must be an HxWx3 uint8 array; it is written as a PNG
    under images/<feature_key>/episode_XXXXXX/frame_XXXXXX.png, its relative path is the row's value in that image column,
    and the trace keeps the PNG sha256 + shape per role. The rehearsal images are SYNTHETIC patterns encoding (identity, seq)
    (`synthetic_image` / `decode_synthetic_image`), which lets the checker verify image <-> frame identity; real pixels
    would carry no such code and that check is declared in info (`image_content`).
  * trace (meta/nexarm_capture_trace.parquet), one row per data row: episode/frame/global index, session_id, tick_now_s,
    state_sample_time_s, complete, row_sha256 (sha256 of the exact state/action lists written), cameras_json (per role:
    identity, seq, host/device stamps, provenance, queue_isolation, age, sync group, image path/sha256/shape) and state_json
    (per arm: issuer, session, seq, generation, t, integrity, values_sha256; or "synthetic_vector" when no samples were given).
  * one capture session per episode: meta/nexarm_splits.json maps every episode to "capture_session_<id>". Session ids are
    unique only within ONE CaptureManager: a rehearsal must drive all episodes from the same manager.

What it does NOT do: it is not a real exporter. No real SDK, no video encoding (PNG files instead of LeRobot mp4), no leader
arm (the action vector is synthetic and labelled so), no real robot. The rejection ledger is the recorder's own account; a
ledger rewritten to claim "nothing rejected" is arithmetically consistent and cannot be refuted from the dataset alone.

`verify_capture_trace()` (called by dataset_check) checks the chain fail-closed: trace rows <-> data rows one-to-one, row
hashes recomputed, every traced bundle complete, session per episode == nexarm_splits, tick times increasing, camera fields
present / verified / within max_age, image columns == trace paths with existing files whose sha256 and decoded shape (and
synthetic identity/seq code) match, state provenance per arm (single issuer/session per episode, increasing seq, age within
bound, values hash == the row's state), and the rejection ledger accounting. An absent trace keeps the dataset checks
unchanged (layered) ONLY when the dataset never declared a rehearsal; a dataset whose info.json declares the trace must have the
trace and the ledger readable (FR23-01). Camera ages are recomputed from tick_now_s - host_monotonic_s and must agree with the
declared age within 1e-6 s and lie within max_age; a given state_sample_time_s must be finite and not after the tick (FR23-02).
With follower samples the row's state_sample_time_s is DERIVED as min(left.t, right.t); a caller-given value that disagrees is a
rejection, never an override, and the checker cross-checks the stored value against the arms' times (FR24-01). Joint values are
mapped from JointSample.name onto the contract positions by NAME (count / duplicate / unknown / missing names reject the tick); the
trace keeps source names, f32 values and the mapping so the checker can re-derive every contract position (FR24-02).
"""
from __future__ import annotations

import hashlib
import io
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
TRACE_COLUMNS = ("episode_index", "frame_index", "index", "session_id", "tick_now_s", "state_sample_time_s", "complete", "row_sha256", "cameras_json", "state_json")
IMAGE_CONTENT_SYNTHETIC = "synthetic_identity_seq_pattern_v1"
ARMS = ("left", "right")
AGE_TOL_S = 1e-6              # tolerance when comparing a declared age with tick_now_s - host_monotonic_s (float64 arithmetic)


def row_sha256(state: list[float], action: list[float]) -> str:
    return hashlib.sha256(json.dumps({"state": list(state), "action": list(action)}, separators=(",", ":")).encode("utf-8")).hexdigest()


def values_sha256(values: list[float]) -> str:
    return hashlib.sha256(json.dumps(list(values), separators=(",", ":")).encode("utf-8")).hexdigest()


def _f32_list(v: Any, n: int) -> list[float] | None:
    try:
        a = np.asarray(v, dtype=np.float64).reshape(-1)
    except Exception:  # noqa: BLE001
        return None
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        return None
    return a.astype(np.float32).astype(np.float64).tolist()


# ---------------------------------------------------------------------------- synthetic images
def identity_digest8(identity: str) -> list[int]:
    return list(hashlib.sha256(identity.encode("utf-8")).digest()[:8])


def synthetic_image(identity: str, seq: int, shape: tuple[int, int, int] = (24, 32, 3)) -> np.ndarray:
    """Deterministic HxWx3 uint8 pattern; row 0 encodes seq (4 bytes big-endian) and the first 8 bytes of sha256(identity)."""
    h, w, c = shape
    if c != 3 or h < 1 or w < 12:
        raise ValueError("shape must be (H>=1, W>=12, 3)")
    rng = np.random.default_rng(int(seq) & 0xFFFFFFFF)
    img = rng.integers(0, 256, size=(h, w, c), dtype=np.uint8)
    code = list(int(seq).to_bytes(4, "big", signed=False)) + identity_digest8(identity)
    for i, b in enumerate(code):
        img[0, i, :] = b
    return img


def decode_synthetic_image(img: np.ndarray) -> tuple[int, list[int]]:
    row = img[0, :12, 0].astype(int).tolist()
    return int.from_bytes(bytes(row[:4]), "big"), row[4:12]


def png_bytes(img: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def load_png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _f32(v: float) -> float:
    return float(np.float32(v))


def arm_contract(arm: str, contract_names: list[str]) -> list[tuple[str, str]]:
    """[(feature_name, base_joint)] of the contract for one arm, in contract order: 'left_shoulder_pan.pos' -> 'shoulder_pan'."""
    out = []
    for n in contract_names:
        if n.startswith(f"{arm}_") and n.endswith(".pos"):
            out.append((n, n[len(arm) + 1:-4]))
    return out


def normalise_joint_name(arm: str, name: str) -> str:
    """Accept 'shoulder_pan', 'left_shoulder_pan' or 'left_shoulder_pan.pos' for arm 'left'; returns the base joint name."""
    n = name
    if n.endswith(".pos"):
        n = n[:-4]
    if n.startswith(f"{arm}_"):
        n = n[len(arm) + 1:]
    return n


def map_arm_joints(arm: str, source: list[tuple[str, float]], contract_names: list[str]) -> tuple[list[float], dict[str, str], list[str]]:
    """Map (source joint name, value) pairs of one arm onto the contract order BY NAME. Returns (ordered values, mapping
    source_name -> feature_name, problems). Problems: count, duplicate:<name>, unknown:<name>, missing:<base>. FR24-02."""
    contract = arm_contract(arm, contract_names)
    expected = {base: feat for feat, base in contract}
    problems: list[str] = []
    seen: dict[str, float] = {}
    mapping: dict[str, str] = {}
    if len(source) != len(contract):
        problems.append(f"count:{len(source)}!={len(contract)}")
    for name, val in source:
        base = normalise_joint_name(arm, name)
        if base not in expected:
            problems.append(f"unknown:{name}")
            continue
        if base in seen:
            problems.append(f"duplicate:{name}")
            continue
        seen[base] = val
        mapping[name] = expected[base]
    for base in expected:
        if base not in seen:
            problems.append(f"missing:{base}")
    if problems:
        return [], mapping, problems
    return [seen[base] for _, base in contract], mapping, []


def _is_image(payload: Any) -> bool:
    return isinstance(payload, np.ndarray) and payload.ndim == 3 and payload.shape[2] == 3 and payload.dtype == np.uint8 and payload.shape[0] >= 1 and payload.shape[1] >= 1


class EpisodeRecorder:
    """Accepts complete bundles (+ state samples) into episodes and writes the dataset + trace. Fake sources only."""

    def __init__(self, root: Path, fps: int, camera_keys: dict[str, str], traced_roles: tuple[str, ...], max_age_s: float, max_state_age_s: float = 0.1,
                 task: str = "synthetic rehearsal (no task semantics)", joint_names: list[str] | None = None, robot_type: str = "nexarm_dual_synthetic_rehearsal",
                 image_shape: tuple[int, int, int] = (24, 32, 3), image_content: str = IMAGE_CONTENT_SYNTHETIC):
        if pa is None:  # pragma: no cover
            raise RuntimeError("pyarrow is required")
        self.root = Path(root)
        self.fps = int(fps)
        self.camera_keys = dict(camera_keys)          # role -> feature key: these roles' payloads are stored as PNG
        self.traced_roles = tuple(traced_roles)       # every role that must be present and complete in an accepted bundle
        if any(r not in self.traced_roles for r in self.camera_keys):
            raise ValueError("every camera key role must be a traced role")
        self.max_age_s = float(max_age_s)
        self.max_state_age_s = float(max_state_age_s)
        self.task = task
        self.names = list(joint_names) if joint_names else dual_arm_feature_names()
        self.n = len(self.names)
        self.robot_type = robot_type
        self.image_shape = tuple(int(x) for x in image_shape)
        self.image_content = image_content
        self.rows: dict[str, list] = {"timestamp": [], "frame_index": [], "episode_index": [], "index": [], "task_index": [], "observation.state": [], "action": [], **{k: [] for k in self.camera_keys.values()}}
        self.trace: dict[str, list] = {c: [] for c in TRACE_COLUMNS}
        self.episodes: list[dict] = []
        self.rejections: dict[str, dict] = {}
        self._ep: dict | None = None
        self._g = 0
        self.state_source: str | None = None          # "guarded_follower_samples" | "synthetic_vector" (fixed by the first accepted tick)
        self.finalized = False

    # ------------------------------------------------------------------ episodes
    def start_episode(self) -> int:
        if self._ep is not None:
            raise RuntimeError("end_episode() before start_episode()")
        e = len(self.episodes)
        self._ep = {"episode_index": e, "session_id": None, "frame": 0, "last_now": None, "from": self._g, "arm_session": {}, "arm_seq": {}}
        self.rejections[str(e)] = {"offered": 0, "accepted": 0, "rejected": []}
        return e

    def _check_samples(self, samples: Any, now: float | None, reasons: list[str]) -> tuple[list[float] | None, dict | None]:
        """Validate two GuardedFollower StateSamples (left, right); return (12-dim values, provenance dict)."""
        if not isinstance(samples, dict) or set(samples) != set(ARMS):
            reasons.append("state_samples_must_be_left_and_right")
            return None, None
        ep = self._ep
        values: list[float] = []
        prov: dict[str, Any] = {}
        for arm in ARMS:
            s = samples[arm]
            flags = {a: getattr(s, a, None) for a in ("usable", "all_valid", "late", "clock_ok", "issuer", "session", "seq", "t", "generation", "integrity", "joints")}
            if flags["usable"] is not True or flags["all_valid"] is not True or flags["late"] or flags["clock_ok"] is not True:
                reasons.append(f"state_sample_not_usable:{arm}:usable={flags['usable']},all_valid={flags['all_valid']},late={flags['late']},clock_ok={flags['clock_ok']}")
                continue
            if not isinstance(flags["issuer"], str) or not flags["issuer"] or not isinstance(flags["session"], str) or not flags["session"] or not isinstance(flags["seq"], int):
                reasons.append(f"state_sample_provenance_missing:{arm}")
                continue
            key = (flags["issuer"], flags["session"])
            if arm in ep["arm_session"] and ep["arm_session"][arm] != key:
                reasons.append(f"state_session_changed_mid_episode:{arm}")
                continue
            if arm in ep["arm_seq"] and flags["seq"] <= ep["arm_seq"][arm]:
                reasons.append(f"state_seq_not_advancing:{arm}:{flags['seq']}<={ep['arm_seq'][arm]}")
                continue
            t = flags["t"]
            if not isinstance(t, (int, float)) or not math.isfinite(t) or now is None or t > now + 1e-9 or now - t > self.max_state_age_s:
                reasons.append(f"state_sample_time_out_of_range:{arm}:t={t!r},now={now!r}")
                continue
            try:
                joints = list(flags["joints"])
                assert joints and all(getattr(j, "valid", False) for j in joints)
                source = [(str(j.name), float(j.value)) for j in joints]
                assert all(math.isfinite(v) for _, v in source)
            except Exception:  # noqa: BLE001
                reasons.append(f"state_sample_joints_invalid:{arm}")
                continue
            ordered, mapping, name_problems = map_arm_joints(arm, source, self.names)      # FR24-02: by NAME, never by position
            if name_problems:
                reasons.append(f"state_joint_names_invalid:{arm}:" + ",".join(name_problems))
                continue
            values.extend(ordered)
            prov[arm] = {"issuer": flags["issuer"], "session": flags["session"], "seq": flags["seq"], "generation": flags["generation"], "t": float(t), "integrity": flags["integrity"], "n_joints": len(ordered),
                         "source_names": [n for n, _ in source], "source_values": [_f32(v) for _, v in source], "mapping": mapping}
        if len(prov) != 2:
            return None, None
        if len(values) != self.n:
            reasons.append(f"state_samples_dim_{len(values)}_expected_{self.n}")
            return None, None
        return values, prov

    def record_tick(self, bundle: dict, state: Any = None, action: Any = None, state_sample_time_s: float | None = None, state_samples: dict | None = None) -> tuple[bool, list[str]]:
        """Offer one tick. Returns (accepted, reasons). Only a complete bundle of the episode's session with an advancing clock,
        valid images for every camera-key role, finite n-dim state/action (state from the two follower samples when given)
        becomes a row; every rejection is recorded with its reasons."""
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
        images: dict[str, np.ndarray] = {}
        for role in self.traced_roles:
            ent = srcs.get(role)
            if not isinstance(ent, dict) or ent.get("frame") is None:
                reasons.append(f"missing_frame:{role}:{(ent or {}).get('reason', 'absent') if isinstance(ent, dict) else 'absent'}")
                continue
            if ent.get("reason"):
                reasons.append(f"flagged_frame:{role}:{ent['reason']}")
            elif not isinstance(ent.get("age_s"), (int, float)) or not math.isfinite(ent["age_s"]) or ent["age_s"] > self.max_age_s or ent["age_s"] < 0:
                reasons.append(f"age_out_of_range:{role}:{ent.get('age_s')!r}")
            if role in self.camera_keys:
                payload = getattr(ent["frame"], "payload", None)
                if not _is_image(payload) or tuple(payload.shape) != self.image_shape:
                    reasons.append(f"image_payload_invalid:{role}:{type(payload).__name__}{getattr(payload, 'shape', '')}")
                else:
                    images[role] = payload
        sid = bundle.get("session_id")
        if not isinstance(sid, int) or isinstance(sid, bool):
            reasons.append("session_id_missing")
        elif ep["session_id"] is not None and sid != ep["session_id"]:
            reasons.append(f"session_changed_mid_episode:{ep['session_id']}->{sid}")
        now = bundle.get("now_s")
        now_ok = isinstance(now, (int, float)) and math.isfinite(now)
        if not now_ok:
            reasons.append("now_s_invalid")
        elif ep["last_now"] is not None and now <= ep["last_now"]:
            reasons.append(f"tick_time_not_advancing:{now}<={ep['last_now']}")
        prov: dict | None = None
        if state_samples is not None:
            if self.state_source == "synthetic_vector":
                reasons.append("state_source_mixed:samples_after_synthetic")
            st_vals, prov = self._check_samples(state_samples, now if now_ok else None, reasons)
            st = _f32_list(st_vals, self.n) if st_vals is not None else None
            if prov:
                derived = min(p["t"] for p in prov.values())                 # FR24-01: the samples are the time source
                given = state_sample_time_s
                if given is not None and isinstance(given, (int, float)) and math.isfinite(given) and abs(float(given) - derived) > AGE_TOL_S:
                    reasons.append(f"state_sample_time_conflicts_with_samples:given={given},min_arm_t={derived}")
                if given is None or (isinstance(given, (int, float)) and math.isfinite(given)):
                    state_sample_time_s = derived                               # never a silent override: derived always wins or the tick is rejected
        else:
            if self.state_source == "guarded_follower_samples":
                reasons.append("state_source_mixed:synthetic_after_samples")
            st = _f32_list(state, self.n)
            if st is None:
                reasons.append("state_invalid")
        ac = _f32_list(action, self.n)
        if ac is None:
            reasons.append("action_invalid")
        if state_sample_time_s is not None and (not isinstance(state_sample_time_s, (int, float)) or not math.isfinite(state_sample_time_s)):
            reasons.append("state_sample_time_invalid")
        if reasons:
            led["rejected"].append({"tick_now_s": now if now_ok else None, "session_id": sid if isinstance(sid, int) else None, "reasons": reasons})
            return False, reasons
        # ---- accepted: images, row and trace entry are written together
        assert st is not None and ac is not None
        if ep["session_id"] is None:
            ep["session_id"] = sid
        if self.state_source is None:
            self.state_source = "guarded_follower_samples" if prov else "synthetic_vector"
        if prov:
            for arm, p in prov.items():
                ep["arm_session"][arm] = (p["issuer"], p["session"])
                ep["arm_seq"][arm] = p["seq"]
        fi = ep["frame"]
        e = ep["episode_index"]
        self.rows["timestamp"].append(fi / self.fps)
        self.rows["frame_index"].append(fi)
        self.rows["episode_index"].append(e)
        self.rows["index"].append(self._g)
        self.rows["task_index"].append(0)
        self.rows["observation.state"].append(st)
        self.rows["action"].append(ac)
        cams = {}
        for role in self.traced_roles:
            fr = srcs[role]["frame"]
            cams[role] = {"identity": fr.identity, "seq": int(fr.seq), "host_monotonic_s": float(fr.host_monotonic_s), "device_time_s": None if fr.device_time_s is None else float(fr.device_time_s),
                          "time_provenance": fr.time_provenance, "queue_isolation": fr.queue_isolation, "age_s": float(srcs[role]["age_s"]), "sync_group": srcs[role].get("sync_group")}
            if role in self.camera_keys:
                key = self.camera_keys[role]
                rel = f"images/{key}/episode_{e:06d}/frame_{fi:06d}.png"
                data = png_bytes(images[role])
                p = self.root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                self.rows[key].append(rel)
                cams[role].update({"image_path": rel, "image_sha256": hashlib.sha256(data).hexdigest(), "image_shape": list(images[role].shape)})
        state_json = {"source": self.state_source, "values_sha256": values_sha256(st), **({"arms": prov} if prov else {})}
        t = self.trace
        t["episode_index"].append(e); t["frame_index"].append(fi); t["index"].append(self._g); t["session_id"].append(sid)
        t["tick_now_s"].append(float(now)); t["state_sample_time_s"].append(None if state_sample_time_s is None else float(state_sample_time_s)); t["complete"].append(True)
        t["row_sha256"].append(row_sha256(st, ac)); t["cameras_json"].append(json.dumps(cams, sort_keys=True)); t["state_json"].append(json.dumps(state_json, sort_keys=True))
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
        h, w, c = self.image_shape
        feats = {"observation.state": {"dtype": "float32", "shape": [self.n], "names": self.names}, "action": {"dtype": "float32", "shape": [self.n], "names": self.names},
                 **{key: {"dtype": "image", "shape": [h, w, c], "names": ["height", "width", "channels"]} for key in self.camera_keys.values()},
                 "timestamp": {"dtype": "float32", "shape": [1]}, "frame_index": {"dtype": "int64", "shape": [1]}, "episode_index": {"dtype": "int64", "shape": [1]}, "index": {"dtype": "int64", "shape": [1]}, "task_index": {"dtype": "int64", "shape": [1]}}
        info = {"codebase_version": "v3.0", "robot_type": self.robot_type, "fps": self.fps, "total_episodes": n_ep, "total_frames": self._g, "total_tasks": 1, "chunks_size": 1000,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": None,
                "splits": {"train": f"0:{len(train)}", "val": f"{len(train)}:{n_ep}"} if val else {"train": f"0:{n_ep}"}, "features": feats,
                "nexarm_rehearsal": {"synthetic": True, "image_sources": "FakeFrameSource bundles carrying synthetic uint8 HxWx3 payloads", "images_stored": True,
                                     "image_storage": "PNG file per row and camera under images/<feature_key>/episode_XXXXXX/frame_XXXXXX.png; the data column holds the relative path (not LeRobot mp4 video)",
                                     "image_content": self.image_content, "image_shape": [h, w, c],
                                     "camera_roles_traced": list(self.traced_roles), "camera_role_to_feature": self.camera_keys, "max_age_s": self.max_age_s,
                                     "state_source": self.state_source, "max_state_age_s": self.max_state_age_s, "action_source": "synthetic vector (no leader arm modelled)",
                                     "state_joint_contract": {arm: [f for f, _ in arm_contract(arm, self.names)] for arm in ARMS},
                                     "state_sample_time_rule": "min over the two arms' StateSample.t (samples path); caller-given value must agree within 1e-6 s or the tick is rejected",
                                     "acceptance_gate": "bundle.complete is True AND every traced role has an unflagged verified frame within max_age AND camera-key roles carry an image payload of the declared shape AND one capture session per episode AND tick time advancing AND (two usable GuardedFollower samples: one issuer/session per arm per episode, increasing seq, sampled within max_state_age_s before the tick | finite n-dim vector) AND finite n-dim action",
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
        schema = pa.schema([("episode_index", pa.int64()), ("frame_index", pa.int64()), ("index", pa.int64()), ("session_id", pa.int64()), ("tick_now_s", pa.float64()),
                            ("state_sample_time_s", pa.float64()), ("complete", pa.bool_()), ("row_sha256", pa.string()), ("cameras_json", pa.string()), ("state_json", pa.string())])
        pq.write_table(pa.table(self.trace, schema=schema), root / TRACE_REL_PATH)
        (root / REJECTIONS_REL_PATH).write_text(json.dumps(self.rejections, indent=1), encoding="utf-8")
        write_stats_record(root, train, "train", generator_name, Path(__file__), {"fps": self.fps, "episodes": n_ep, "train": train, "synthetic": True, "images_stored": True, "state_source": self.state_source, **(parameters or {})})
        self.finalized = True
        return root


# ---------------------------------------------------------------------------- verification
def verify_capture_trace(root: Path, required_roles: tuple[str, ...] | None = None) -> tuple[dict[str, bool], dict[str, Any]]:
    """Fail-closed verification of the row provenance chain (see module docstring). Layered: no trace -> no checks, metrics only."""
    root = Path(root)
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}
    # FR23-01: the CURRENT declaration decides whether the trace is required. A dataset whose info.json declares a
    # nexarm_rehearsal block (trace / rejections paths) must have both files readable; a legacy dataset that never declared a
    # capture trace and has none is simply "absent" (no capture_trace checks).
    try:
        info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        info = {}
    reh = info.get("nexarm_rehearsal") if isinstance(info.get("nexarm_rehearsal"), dict) else {}
    declared = bool(reh)
    tp = root / (reh.get("trace") if isinstance(reh.get("trace"), str) else TRACE_REL_PATH)
    lp = root / (reh.get("rejections") if isinstance(reh.get("rejections"), str) else REJECTIONS_REL_PATH)
    if not tp.exists() and not declared:
        metrics["capture_trace"] = "absent"
        return checks, metrics
    if declared:
        checks["capture_trace_declared_files_present"] = tp.exists() and lp.exists()
        metrics["capture_trace_declared_files"] = {"trace": tp.relative_to(root).as_posix(), "trace_present": tp.exists(), "rejections": lp.relative_to(root).as_posix(), "rejections_present": lp.exists()}
        if not tp.exists():
            metrics["capture_trace"] = "declared_but_missing"
            checks["capture_trace_readable"] = False
            return checks, metrics
    metrics["capture_trace"] = "present" if declared else "present_undeclared"
    try:
        tr = pq.read_table(tp).to_pydict()
        assert all(c in tr for c in TRACE_COLUMNS)
        checks["capture_trace_readable"] = True
    except Exception as e:  # noqa: BLE001
        checks["capture_trace_readable"] = False
        metrics["capture_trace_error"] = f"{type(e).__name__}: {e}"
        return checks, metrics
    feats = info.get("features") if isinstance(info.get("features"), dict) else {}
    roles = tuple(required_roles) if required_roles else tuple(reh.get("camera_roles_traced") or [])
    max_age = reh.get("max_age_s") if isinstance(reh.get("max_age_s"), (int, float)) else None
    max_state_age = reh.get("max_state_age_s") if isinstance(reh.get("max_state_age_s"), (int, float)) else None
    images_stored = reh.get("images_stored")
    role_to_key = reh.get("camera_role_to_feature") if isinstance(reh.get("camera_role_to_feature"), dict) else {}
    image_shape = reh.get("image_shape") if isinstance(reh.get("image_shape"), list) else None
    state_source = reh.get("state_source")
    checks["capture_trace_declared_in_info"] = bool(roles) and max_age is not None and isinstance(images_stored, bool) and state_source in ("guarded_follower_samples", "synthetic_vector") \
        and (not images_stored or (bool(role_to_key) and image_shape is not None and all(k in feats and feats[k].get("dtype") == "image" for k in role_to_key.values())))
    # data rows (incl. image columns)
    files = sorted((root / "data").rglob("*.parquet"))
    data: dict[tuple[int, int, int], dict] = {}
    dup_data = 0
    img_cols_present: set[str] = set()
    for f in files:
        d = pq.read_table(f).to_pydict()
        img_cols_present |= {k for k in d if k in set(role_to_key.values())}
        for i in range(len(d["index"])):
            key = (int(d["episode_index"][i]), int(d["frame_index"][i]), int(d["index"][i]))
            if key in data:
                dup_data += 1
            data[key] = {"state": d["observation.state"][i], "action": d["action"][i], "images": {k: d[k][i] for k in role_to_key.values() if k in d}}
    n_tr = len(tr["index"])
    tkeys = [(int(tr["episode_index"][i]), int(tr["frame_index"][i]), int(tr["index"][i])) for i in range(n_tr)]
    checks["capture_trace_rows_one_to_one"] = dup_data == 0 and len(set(tkeys)) == n_tr and set(tkeys) == set(data) and n_tr > 0
    metrics["capture_trace_rows"] = {"trace": n_tr, "data": len(data), "trace_only": len(set(tkeys) - set(data)), "data_only": len(set(data) - set(tkeys))}
    bad_hash = [k for i, k in enumerate(tkeys) if k in data and row_sha256(data[k]["state"], data[k]["action"]) != tr["row_sha256"][i]]
    checks["capture_trace_row_hash_matches"] = not bad_hash and checks["capture_trace_rows_one_to_one"]
    metrics["capture_trace_row_hash_mismatches"] = bad_hash[:10]
    checks["capture_trace_all_complete"] = n_tr > 0 and all(v is True for v in tr["complete"])
    # sessions
    try:
        sess = json.loads((root / "meta" / "nexarm_splits.json").read_text(encoding="utf-8")).get("sessions", {})
    except Exception:  # noqa: BLE001
        sess = {}
    by_ep: dict[int, set[int]] = {}
    for i in range(n_tr):
        by_ep.setdefault(int(tr["episode_index"][i]), set()).add(int(tr["session_id"][i]))
    checks["capture_trace_session_per_episode_matches_splits"] = bool(by_ep) and all(len(s) == 1 for s in by_ep.values()) and all(sess.get(str(e)) == f"capture_session_{next(iter(s))}" for e, s in by_ep.items())
    metrics["capture_trace_sessions"] = {str(e): sorted(s) for e, s in by_ep.items()}
    # tick times (strictly increasing within an episode) and state sample times (None allowed; a given value must be finite and <= tick)
    inc = True
    last: dict[int, float] = {}
    st_time_problems: list[str] = []
    for i in range(n_tr):
        e, t = int(tr["episode_index"][i]), tr["tick_now_s"][i]
        if t is None or not math.isfinite(t) or (e in last and t <= last[e]):
            inc = False
        last[e] = t if t is not None else float("nan")
        sst = tr["state_sample_time_s"][i]
        if sst is not None:
            if not isinstance(sst, (int, float)) or not math.isfinite(sst):
                st_time_problems.append(f"row{i}:state_sample_time_not_finite:{sst!r}")
            elif t is not None and math.isfinite(t) and (sst > t + AGE_TOL_S or (max_state_age is not None and t - sst > max_state_age + AGE_TOL_S)):
                st_time_problems.append(f"row{i}:state_sample_time_out_of_range:{sst!r}")
    checks["capture_trace_tick_times_increasing"] = inc and n_tr > 0
    checks["capture_trace_state_sample_times_valid"] = not st_time_problems
    metrics["capture_trace_state_time_problems"] = st_time_problems[:10]
    # cameras + images
    cam_problems: list[str] = []
    img_problems: list[str] = []
    for i in range(n_tr):
        k = tkeys[i]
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
            # FR23-02: the declared age must be the tick clock minus the camera host stamp (finite, non-negative, within max_age)
            tick = tr["tick_now_s"][i]
            host = c.get("host_monotonic_s")
            if isinstance(tick, (int, float)) and math.isfinite(tick) and isinstance(host, (int, float)) and math.isfinite(host):
                age_from_times = tick - host
                if age_from_times < -AGE_TOL_S or (max_age is not None and age_from_times > max_age + AGE_TOL_S):
                    cam_problems.append(f"row{i}:{role}:age_from_times_out_of_range:{age_from_times:.6f}")
                if isinstance(age, (int, float)) and math.isfinite(age) and abs(age_from_times - age) > AGE_TOL_S:
                    cam_problems.append(f"row{i}:{role}:age_inconsistent:declared={age},tick-host={age_from_times:.6f}")
            if c.get("queue_isolation") != "verified":
                cam_problems.append(f"row{i}:{role}:queue_isolation:{c.get('queue_isolation')!r}")
            if images_stored and role in role_to_key:
                key = role_to_key[role]
                rel, sha, shp = c.get("image_path"), c.get("image_sha256"), c.get("image_shape")
                col_val = data.get(k, {}).get("images", {}).get(key) if k in data else None
                if not isinstance(rel, str) or not rel.startswith("images/"):
                    img_problems.append(f"row{i}:{role}:trace_image_path_missing")
                    continue
                if col_val != rel:
                    img_problems.append(f"row{i}:{role}:data_column_path_mismatch:{col_val!r}")
                p = root / rel
                if not p.exists():
                    img_problems.append(f"row{i}:{role}:file_missing:{rel}")
                    continue
                data_bytes = p.read_bytes()
                if hashlib.sha256(data_bytes).hexdigest() != sha:
                    img_problems.append(f"row{i}:{role}:sha256_mismatch:{rel}")
                try:
                    arr = load_png(p)
                except Exception as e:  # noqa: BLE001
                    img_problems.append(f"row{i}:{role}:undecodable:{type(e).__name__}")
                    continue
                if list(arr.shape) != list(image_shape or []) or list(arr.shape) != list(shp or []):
                    img_problems.append(f"row{i}:{role}:shape_mismatch:{list(arr.shape)}")
                    continue
                if reh.get("image_content") == IMAGE_CONTENT_SYNTHETIC:
                    seq_dec, dig = decode_synthetic_image(arr)
                    if seq_dec != c.get("seq") or dig != identity_digest8(c.get("identity", "")):
                        img_problems.append(f"row{i}:{role}:image_code_mismatch:seq={seq_dec},trace_seq={c.get('seq')}")
    if images_stored and not role_to_key:
        img_problems.append("images_stored_but_no_camera_feature_map")
    if not images_stored and img_cols_present:
        img_problems.append(f"images_not_declared_but_columns_present:{sorted(img_cols_present)}")
    checks["capture_trace_cameras_recorded"] = not cam_problems and bool(roles)
    checks["capture_trace_images_bound"] = not img_problems and (not images_stored or n_tr > 0)
    metrics["capture_trace_camera_problems"] = cam_problems[:10]
    metrics["capture_trace_image_problems"] = img_problems[:10]
    metrics["capture_trace_images"] = {"stored": images_stored, "rows_checked": n_tr if images_stored else 0, "roles": sorted(role_to_key)}
    # state provenance
    st_problems: list[str] = []
    arm_sess: dict[tuple[int, str], set[tuple[str, str]]] = {}
    arm_last_seq: dict[tuple[int, str], int] = {}
    for i in range(n_tr):
        k = tkeys[i]
        try:
            sj = json.loads(tr["state_json"][i])
        except Exception:  # noqa: BLE001
            st_problems.append(f"row{i}:state_json_unreadable")
            continue
        if sj.get("source") != state_source:
            st_problems.append(f"row{i}:source_mismatch:{sj.get('source')!r}")
        if k in data and sj.get("values_sha256") != values_sha256(data[k]["state"]):
            st_problems.append(f"row{i}:values_sha256_mismatch")
        if state_source == "guarded_follower_samples":
            arms = sj.get("arms") if isinstance(sj.get("arms"), dict) else {}
            if set(arms) != set(ARMS):
                st_problems.append(f"row{i}:arms_missing")
                continue
            # FR24-01: the stored state_sample_time_s must be min(arms.t), not merely within range
            arm_ts = [p.get("t") for p in arms.values() if isinstance(p, dict)]
            sst = tr["state_sample_time_s"][i]
            if all(isinstance(t_, (int, float)) and math.isfinite(t_) for t_ in arm_ts) and len(arm_ts) == 2:
                if sst is None or not isinstance(sst, (int, float)) or not math.isfinite(sst) or abs(sst - min(arm_ts)) > AGE_TOL_S:
                    st_problems.append(f"row{i}:state_sample_time_not_min_arms_t:stored={sst!r},min={min(arm_ts)}")
            # FR24-02: source joint names / values / mapping must reproduce the row's state at the contract positions
            feat_names = list((feats.get("observation.state") or {}).get("names") or [])
            row_state = data[k]["state"] if k in data else None
            for arm, p in arms.items():
                if not isinstance(p, dict):
                    continue
                names_, vals_, mapping_ = p.get("source_names"), p.get("source_values"), p.get("mapping")
                if not isinstance(names_, list) or not isinstance(vals_, list) or not isinstance(mapping_, dict) or len(names_) != len(vals_):
                    st_problems.append(f"row{i}:{arm}:joint_names_missing")
                    continue
                ordered, mapping_chk, probs = map_arm_joints(arm, list(zip([str(n) for n in names_], [float(v) if isinstance(v, (int, float)) else float("nan") for v in vals_])), feat_names)
                if probs:
                    st_problems.append(f"row{i}:{arm}:joint_names_invalid:" + ",".join(probs))
                    continue
                if mapping_ != mapping_chk:
                    st_problems.append(f"row{i}:{arm}:joint_mapping_mismatch")
                    continue
                if row_state is not None:
                    for feat, base in arm_contract(arm, feat_names):
                        idx = feat_names.index(feat)
                        src_val = next(v for n, v in zip(names_, vals_) if normalise_joint_name(arm, str(n)) == base)
                        if idx >= len(row_state) or _f32(row_state[idx]) != _f32(src_val):
                            st_problems.append(f"row{i}:{arm}:joint_value_mismatch:{feat}")
                            break
            for arm, p in arms.items():
                if not isinstance(p, dict) or not isinstance(p.get("issuer"), str) or not p["issuer"] or not isinstance(p.get("session"), str) or not p["session"] or not isinstance(p.get("seq"), int):
                    st_problems.append(f"row{i}:{arm}:provenance_malformed")
                    continue
                t = p.get("t")
                if not isinstance(t, (int, float)) or not math.isfinite(t) or t > tr["tick_now_s"][i] + 1e-9 or (max_state_age is not None and tr["tick_now_s"][i] - t > max_state_age):
                    st_problems.append(f"row{i}:{arm}:sample_time_out_of_range:{t!r}")
                ek = (k[0], arm)
                arm_sess.setdefault(ek, set()).add((p["issuer"], p["session"]))
                if ek in arm_last_seq and p["seq"] <= arm_last_seq[ek]:
                    st_problems.append(f"row{i}:{arm}:seq_not_increasing:{p['seq']}<={arm_last_seq[ek]}")
                arm_last_seq[ek] = p["seq"]
    for ek, s in arm_sess.items():
        if len(s) != 1:
            st_problems.append(f"episode{ek[0]}:{ek[1]}:multiple_state_sessions:{sorted(s)}")
    checks["capture_trace_state_provenance"] = not st_problems and n_tr > 0
    metrics["capture_trace_state_problems"] = st_problems[:10]
    metrics["capture_trace_state_source"] = state_source
    # rejection ledger
    try:
        led = json.loads(lp.read_text(encoding="utf-8"))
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
