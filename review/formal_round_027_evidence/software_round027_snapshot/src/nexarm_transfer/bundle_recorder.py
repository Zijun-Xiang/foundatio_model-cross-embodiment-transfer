"""Synthetic rehearsal of the capture -> dataset chain (M3; supervisor rounds 22-25, codex_to_claude_022-025, CLAUDE.md).
OFFLINE. FAKE CAMERAS (FakeFrameSource) AND FAKE ROBOT BUSES (FakeFrameBus) ONLY.

`EpisodeRecorder` takes, per tick, a `CaptureManager.select_for_tick()` bundle, the robot state of the same tick (two
`GuardedFollower.read_state()` samples - left and right arm - or a plain vector) and the action vector, and writes a
LeRobot-v3-style dataset that the LOCKED vendored reader can load, together with a CAPTURE TRACE that binds every written
row to everything it came from:

  * acceptance gate: `bundle["complete"] is True`; every traced camera role has an unflagged, queue-verified frame with
    0 <= age <= max_age; camera-key roles carry an HxWx3 uint8 image payload of the declared shape; the bundle's session is
    the episode's single session; the owned-clock tick time advances; the action vector is finite and n-dim; with follower
    samples: usable, all_valid, not late, clock_ok, one issuer/session per arm per episode with strictly increasing seq,
    sampled within max_state_age_s before the tick, six uniquely named joints per arm mapped onto the contract BY NAME, and
    the row's state time is DERIVED as min(left.t, right.t) (a disagreeing caller value rejects the tick). Anything else is
    REJECTED with reasons and never becomes a row or an image (meta/nexarm_capture_rejections.json keeps offered / accepted /
    rejected per capture episode).
  * SEGMENTATION (round 26): a capture episode is cut into contiguous segments wherever the owned-clock gap between two
    accepted ticks exceeds period + segment_gap_tol_s (a rejected tick, a stall) or the tick jitter inside a segment exceeds
    tick_jitter_tol_s. Each segment becomes ONE LeRobot episode: frame_index 0..n-1, timestamp = frame_index / fps, which is
    then a faithful description of real time inside the segment (verified against the owned clock) - the real gap between
    segments is never compressed into a 1/fps row step. The locked reader clamps action chunks at episode boundaries, so a
    chunk can never cross an unprocessed break; no action is fabricated to fill a short segment. meta/nexarm_segments.json
    maps every LeRobot episode to (capture episode, capture session, segment index, row range, tick start/end, real gap
    before). Every segment keeps the capture session of its episode (meta/nexarm_splits.json), so the dataset checker's
    session rule keeps all segments of one session in one split; statistics use the train split only.
  * images: written as a PNG under images/<feature_key>/capture_XXXXXX/row_XXXXXX.png AND embedded in the data parquet as
    the HF `Image` struct {bytes, path} (the storage the locked reader decodes natively; a bare relative path column is NOT
    loadable by it: the reader resolves it against the working directory). The trace keeps the PNG sha256 + shape per role.
    Rehearsal images are SYNTHETIC patterns encoding (identity, seq) so the checker can verify image <-> frame identity.
  * trace (meta/nexarm_capture_trace.parquet), one row per data row: LeRobot episode/frame/global index, capture episode /
    capture row / segment index, session_id, tick_now_s, state_sample_time_s, complete, row_sha256, cameras_json, state_json.

Not a real exporter: no real SDK, no video encoding, no leader arm (the action vector is synthetic and labelled so), no real
robot. Session ids are unique only within ONE CaptureManager. The rejection ledger is the recorder's own account.

`verify_capture_trace()` (called by dataset_check) checks the chain fail-closed, including (round 26) the segment policy:
segments.json present and consistent with the episodes metadata, every trace row's capture episode / segment, in-segment
tick spacing against the row timestamps, recorded real gaps at the breaks, and the HF image struct (path + bytes hash).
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
SEGMENTS_REL_PATH = "meta/nexarm_segments.json"
TRACE_COLUMNS = ("episode_index", "frame_index", "index", "capture_episode_index", "capture_row_index", "segment_index", "session_id", "tick_now_s", "state_sample_time_s",
                 "complete", "row_sha256", "cameras_json", "state_json")
IMAGE_CONTENT_SYNTHETIC = "synthetic_identity_seq_pattern_v1"
IMAGE_STORAGE_HF_STRUCT = "hf_image_struct_bytes_path_in_parquet_plus_png_file"
ARMS = ("left", "right")
AGE_TOL_S = 1e-6              # tolerance when comparing a declared age with tick_now_s - host_monotonic_s (float64 arithmetic)


def validate_segmentation_policy(fps: Any, period_s: Any, segment_gap_tol_s: Any, tick_jitter_tol_s: Any) -> list[str]:
    """FR26-01: a segmentation policy is valid only when fps is a positive int, period == 1/fps, and both tolerances are finite,
    non-negative and bounded so that a break can never be hidden: 0 <= gap tol < period (one dropped tick = a 2-period gap must
    split), 0 <= jitter tol < period / 2 (a tick cannot be attributed to the wrong row). Returns the list of problems (empty = valid)."""
    problems: list[str] = []
    if not isinstance(fps, int) or isinstance(fps, bool) or fps <= 0:
        problems.append(f"fps_invalid:{fps!r}")
        return problems
    nominal = 1.0 / fps
    for name, v in (("period_s", period_s), ("segment_gap_tol_s", segment_gap_tol_s), ("tick_jitter_tol_s", tick_jitter_tol_s)):
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            problems.append(f"{name}_not_finite:{v!r}")
    if problems:
        return problems
    if abs(period_s - nominal) > 1e-9:
        problems.append(f"period_mismatch:{period_s}!=1/{fps}")
    if segment_gap_tol_s < 0 or segment_gap_tol_s >= nominal:
        problems.append(f"segment_gap_tol_out_of_range:{segment_gap_tol_s} (valid 0 <= tol < {nominal})")
    if tick_jitter_tol_s < 0 or tick_jitter_tol_s >= nominal / 2:
        problems.append(f"tick_jitter_tol_out_of_range:{tick_jitter_tol_s} (valid 0 <= tol < {nominal / 2})")
    return problems


def derive_segments(ticks: list[float], period_s: float, segment_gap_tol_s: float, tick_jitter_tol_s: float) -> list[tuple[int, int, str | None]]:
    """Split a capture episode's accepted tick times into contiguous segments [(start, end, break_reason_of_this_segment)].
    Shared by the writer, the dataset checker and the reader stage so a wrong segments definition is always detectable."""
    segs: list[tuple[int, int, str | None]] = []
    start = 0
    reason: str | None = None
    for i in range(1, len(ticks) + 1):
        if i == len(ticks):
            segs.append((start, i, reason))
            break
        gap = ticks[i] - ticks[i - 1]
        jitter = abs((ticks[i] - ticks[start]) - (i - start) * period_s)
        if not (gap <= period_s + segment_gap_tol_s):          # written so that a non-finite value can never disable the comparison
            segs.append((start, i, reason))
            start, reason = i, f"gap:{gap:.6f}s>{period_s + segment_gap_tol_s:.6f}s"
        elif not (jitter <= tick_jitter_tol_s):
            segs.append((start, i, reason))
            start, reason = i, f"jitter:{jitter:.6f}s>{tick_jitter_tol_s:.6f}s"
    return segs


def _image_struct_type():
    return pa.struct([("bytes", pa.binary()), ("path", pa.string())])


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


def _f32(v: float) -> float:
    return float(np.float32(v))


# ---------------------------------------------------------------------------- joint-name mapping (FR24-02)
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
    source_name -> feature_name, problems). Problems: count, duplicate:<name>, unknown:<name>, missing:<base>."""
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


def _is_image(payload: Any) -> bool:
    return isinstance(payload, np.ndarray) and payload.ndim == 3 and payload.shape[2] == 3 and payload.dtype == np.uint8 and payload.shape[0] >= 1 and payload.shape[1] >= 1


# ---------------------------------------------------------------------------- recorder
class EpisodeRecorder:
    """Accepts complete bundles (+ state samples) into capture episodes, segments them at breaks and writes the dataset + trace."""

    def __init__(self, root: Path, fps: int, camera_keys: dict[str, str], traced_roles: tuple[str, ...], max_age_s: float, max_state_age_s: float = 0.1,
                 task: str = "synthetic rehearsal (no task semantics)", joint_names: list[str] | None = None, robot_type: str = "nexarm_dual_synthetic_rehearsal",
                 image_shape: tuple[int, int, int] = (24, 32, 3), image_content: str = IMAGE_CONTENT_SYNTHETIC, segment_gap_tol_s: float | None = None,
                 tick_jitter_tol_s: float | None = None):
        if pa is None:  # pragma: no cover
            raise RuntimeError("pyarrow is required")
        self.root = Path(root)
        if not isinstance(fps, int) or isinstance(fps, bool) or fps <= 0:
            raise ValueError(f"fps must be a positive int, got {fps!r}")
        self.fps = fps
        self.period_s = 1.0 / self.fps
        self.segment_gap_tol_s = segment_gap_tol_s if segment_gap_tol_s is not None else 0.5 * self.period_s   # gap > period + tol -> new segment
        self.tick_jitter_tol_s = tick_jitter_tol_s if tick_jitter_tol_s is not None else 0.25 * self.period_s   # |(tick - t0) - k/fps| <= tol inside a segment
        bad = validate_segmentation_policy(self.fps, self.period_s, self.segment_gap_tol_s, self.tick_jitter_tol_s)
        if bad:
            raise ValueError("invalid segmentation policy (FR26-01): " + "; ".join(bad))
        self.segment_gap_tol_s, self.tick_jitter_tol_s = float(self.segment_gap_tol_s), float(self.tick_jitter_tol_s)
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        self.camera_keys = dict(camera_keys)          # role -> feature key: these roles' payloads are stored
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
        self.episodes: list[dict] = []                # LeRobot episodes (= segments)
        self.segments: list[dict] = []
        self.capture_episodes: list[dict] = []
        self.rejections: dict[str, dict] = {}
        self._ep: dict | None = None
        self._g = 0
        self.state_source: str | None = None          # "guarded_follower_samples" | "synthetic_vector" (fixed by the first accepted tick)
        self.finalized = False

    # ------------------------------------------------------------------ episodes
    def start_episode(self) -> int:
        if self._ep is not None:
            raise RuntimeError("end_episode() before start_episode()")
        e = len(self.rejections)
        self._ep = {"capture_episode": e, "session_id": None, "last_now": None, "arm_session": {}, "arm_seq": {}, "buffer": []}
        self.rejections[str(e)] = {"offered": 0, "accepted": 0, "rejected": []}
        return e

    def _check_samples(self, samples: Any, now: float | None, reasons: list[str]) -> tuple[list[float] | None, dict | None]:
        """Validate two GuardedFollower StateSamples (left, right); return (12-dim values in contract order, provenance dict)."""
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
        """Offer one tick. Returns (accepted, reasons). Accepted ticks are buffered in the capture episode and segmented at end_episode()."""
        if self._ep is None:
            raise RuntimeError("start_episode() first")
        ep = self._ep
        led = self.rejections[str(ep["capture_episode"])]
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
        # ---- accepted: images are written now (capture numbering); the row joins the capture-episode buffer
        assert st is not None and ac is not None
        if ep["session_id"] is None:
            ep["session_id"] = sid
        if self.state_source is None:
            self.state_source = "guarded_follower_samples" if prov else "synthetic_vector"
        if prov:
            for arm, p in prov.items():
                ep["arm_session"][arm] = (p["issuer"], p["session"])
                ep["arm_seq"][arm] = p["seq"]
        ce, r = ep["capture_episode"], len(ep["buffer"])
        cams: dict[str, Any] = {}
        img_cols: dict[str, dict] = {}
        for role in self.traced_roles:
            fr = srcs[role]["frame"]
            cams[role] = {"identity": fr.identity, "seq": int(fr.seq), "host_monotonic_s": float(fr.host_monotonic_s), "device_time_s": None if fr.device_time_s is None else float(fr.device_time_s),
                          "time_provenance": fr.time_provenance, "queue_isolation": fr.queue_isolation, "age_s": float(srcs[role]["age_s"]), "sync_group": srcs[role].get("sync_group")}
            if role in self.camera_keys:
                key = self.camera_keys[role]
                rel = f"images/{key}/capture_{ce:06d}/row_{r:06d}.png"
                data = png_bytes(images[role])
                p = self.root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                img_cols[key] = {"bytes": data, "path": rel}
                cams[role].update({"image_path": rel, "image_sha256": hashlib.sha256(data).hexdigest(), "image_shape": list(images[role].shape)})
        state_json = {"source": self.state_source, "values_sha256": values_sha256(st), **({"arms": prov} if prov else {})}
        ep["buffer"].append({"tick": float(now), "sst": None if state_sample_time_s is None else float(state_sample_time_s), "sid": sid, "st": st, "ac": ac, "cams": cams, "state_json": state_json, "img_cols": img_cols})
        ep["last_now"] = float(now)
        led["accepted"] += 1
        return True, []

    def _segment(self, buffer: list[dict]) -> list[tuple[int, int, str | None]]:
        """Split the accepted rows of a capture episode into contiguous segments (shared derive_segments, FR26-01)."""
        return derive_segments([row["tick"] for row in buffer], self.period_s, self.segment_gap_tol_s, self.tick_jitter_tol_s)

    def end_episode(self) -> dict:
        if self._ep is None:
            raise RuntimeError("no open episode")
        ep = self._ep
        buf = ep["buffer"]
        if not buf:
            raise RuntimeError("episode has no accepted rows (every offered tick was rejected); not written")
        ce, sid = ep["capture_episode"], ep["session_id"]
        made: list[int] = []
        prev_end_tick: float | None = None
        for si, (a, b, why) in enumerate(self._segment(buf)):
            le = len(self.episodes)
            row_from = self._g
            for fi, row in enumerate(buf[a:b]):
                self.rows["timestamp"].append(_f32(fi / self.fps))
                self.rows["frame_index"].append(fi)
                self.rows["episode_index"].append(le)
                self.rows["index"].append(self._g)
                self.rows["task_index"].append(0)
                self.rows["observation.state"].append(row["st"])
                self.rows["action"].append(row["ac"])
                for key in self.camera_keys.values():
                    self.rows[key].append(row["img_cols"][key])
                t = self.trace
                t["episode_index"].append(le); t["frame_index"].append(fi); t["index"].append(self._g); t["capture_episode_index"].append(ce); t["capture_row_index"].append(a + fi); t["segment_index"].append(si)
                t["session_id"].append(row["sid"]); t["tick_now_s"].append(row["tick"]); t["state_sample_time_s"].append(row["sst"]); t["complete"].append(True)
                t["row_sha256"].append(row_sha256(row["st"], row["ac"])); t["cameras_json"].append(json.dumps(row["cams"], sort_keys=True)); t["state_json"].append(json.dumps(row["state_json"], sort_keys=True))
                self._g += 1
            seg = {"lerobot_episode": le, "capture_episode": ce, "capture_session": sid, "segment_index": si, "row_from": row_from, "row_to": self._g, "n_rows": b - a,
                   "capture_rows": [a, b], "tick_start_s": buf[a]["tick"], "tick_end_s": buf[b - 1]["tick"], "gap_before_s": None if prev_end_tick is None else buf[a]["tick"] - prev_end_tick, "break_reason": why}
            self.segments.append(seg)
            self.episodes.append({"episode_index": le, "length": b - a, "dataset_from_index": row_from, "dataset_to_index": self._g, "tasks": [self.task], "data/chunk_index": 0, "data/file_index": 0,
                                  "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0, "session_id": sid})
            made.append(le)
            prev_end_tick = buf[b - 1]["tick"]
        rec = {"capture_episode": ce, "session_id": sid, "accepted_rows": len(buf), "lerobot_episodes": made, "n_segments": len(made)}
        self.capture_episodes.append(rec)
        self._ep = None
        return rec

    # ------------------------------------------------------------------ output
    def finalize(self, train_capture_episodes: list[int], generator_name: str = "nexarm_transfer.bundle_recorder.EpisodeRecorder", parameters: dict | None = None) -> Path:
        if self._ep is not None:
            raise RuntimeError("end_episode() before finalize()")
        if not self.episodes:
            raise RuntimeError("no episodes")
        n_cap = len(self.capture_episodes)
        train_cap = sorted(int(e) for e in train_capture_episodes)
        if not train_cap or any(e < 0 or e >= n_cap for e in train_cap) or train_cap != list(range(len(train_cap))):
            raise ValueError("train capture episodes must be the leading contiguous range 0..k-1 of the capture episodes (LeRobot split ranges)")
        train = sorted(le for ce in train_cap for le in self.capture_episodes[ce]["lerobot_episodes"])    # every segment of a train capture episode
        n_ep = len(self.episodes)
        val = [e for e in range(n_ep) if e not in train]
        assert train == list(range(len(train)))
        root = self.root
        (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
        (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        h, w, c = self.image_shape
        feats = {"observation.state": {"dtype": "float32", "shape": [self.n], "names": self.names}, "action": {"dtype": "float32", "shape": [self.n], "names": self.names},
                 **{key: {"dtype": "image", "shape": [h, w, c], "names": ["height", "width", "channels"]} for key in self.camera_keys.values()},
                 "timestamp": {"dtype": "float32", "shape": [1]}, "frame_index": {"dtype": "int64", "shape": [1]}, "episode_index": {"dtype": "int64", "shape": [1]}, "index": {"dtype": "int64", "shape": [1]}, "task_index": {"dtype": "int64", "shape": [1]}}
        info = {"codebase_version": "v3.0", "robot_type": self.robot_type, "fps": self.fps, "total_episodes": n_ep, "total_frames": self._g, "total_tasks": 1, "chunks_size": 1000,
                "data_files_size_in_mb": 100, "video_files_size_in_mb": 200,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": None,
                "splits": {"train": f"0:{len(train)}", "val": f"{len(train)}:{n_ep}"} if val else {"train": f"0:{n_ep}"}, "features": feats,
                "nexarm_rehearsal": {"synthetic": True, "image_sources": "FakeFrameSource bundles carrying synthetic uint8 HxWx3 payloads", "images_stored": True,
                                     "image_storage": IMAGE_STORAGE_HF_STRUCT,
                                     "image_storage_note": "data column = HF Image struct {bytes, path} (decoded natively by the locked reader); the same PNG is on disk at `path` (images/<key>/capture_XXXXXX/row_XXXXXX.png). A bare relative-path column is NOT loadable by the locked reader (resolved against the working directory).",
                                     "image_content": self.image_content, "image_shape": [h, w, c],
                                     "camera_roles_traced": list(self.traced_roles), "camera_role_to_feature": self.camera_keys, "max_age_s": self.max_age_s,
                                     "state_source": self.state_source, "max_state_age_s": self.max_state_age_s, "action_source": "synthetic vector (no leader arm modelled)",
                                     "state_joint_contract": {arm: [f for f, _ in arm_contract(arm, self.names)] for arm in ARMS},
                                     "state_sample_time_rule": "min over the two arms' StateSample.t (samples path); caller-given value must agree within 1e-6 s or the tick is rejected",
                                     "segmentation": {"policy": "one LeRobot episode per contiguous segment of accepted ticks; a new segment starts when the owned-clock gap exceeds period + segment_gap_tol_s or the in-segment jitter exceeds tick_jitter_tol_s; timestamp = frame_index / fps is faithful to real time inside a segment; the real gap between segments is recorded, never compressed; no action is fabricated; the locked reader clamps action chunks at episode boundaries",
                                                      "period_s": self.period_s, "segment_gap_tol_s": self.segment_gap_tol_s, "tick_jitter_tol_s": self.tick_jitter_tol_s, "segments": SEGMENTS_REL_PATH,
                                                      "split_rule": "train = every segment of the train CAPTURE episodes (leading range); every segment keeps its capture session in nexarm_splits.json so no session spans two splits; statistics from the train split only"},
                                     "task": self.task,
                                     "acceptance_gate": "bundle.complete is True AND every traced role has an unflagged verified frame within max_age AND camera-key roles carry an image payload of the declared shape AND one capture session per episode AND tick time advancing AND (two usable GuardedFollower samples mapped by joint name with derived min time | finite n-dim vector) AND finite n-dim action",
                                     "trace": TRACE_REL_PATH, "rejections": REJECTIONS_REL_PATH}}
        (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
        import pandas as pd

        pd.DataFrame({"task_index": [0]}, index=pd.Index([self.task], name="task")).to_parquet(root / "meta" / "tasks.parquet")
        eps = {k: [e[k] for e in self.episodes] for k in ("episode_index", "length", "dataset_from_index", "dataset_to_index", "tasks", "data/chunk_index", "data/file_index", "meta/episodes/chunk_index", "meta/episodes/file_index")}
        pq.write_table(pa.table(eps), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        data_schema = pa.schema([("timestamp", pa.float32()), ("frame_index", pa.int64()), ("episode_index", pa.int64()), ("index", pa.int64()), ("task_index", pa.int64()),
                                 ("observation.state", pa.list_(pa.float32(), self.n)), ("action", pa.list_(pa.float32(), self.n)), *[(key, _image_struct_type()) for key in self.camera_keys.values()]])
        pq.write_table(pa.table({k: pa.array(self.rows[k], type=data_schema.field(k).type) for k in data_schema.names}, schema=data_schema), root / "data" / "chunk-000" / "file-000.parquet")
        (root / "meta" / "nexarm_splits.json").write_text(json.dumps({"sessions": {str(e["episode_index"]): f"capture_session_{e['session_id']}" for e in self.episodes},
                                                                      "note": "LeRobot episode (segment) -> CaptureManager session of its capture episode; splits must not cut a session"}), encoding="utf-8")
        (root / SEGMENTS_REL_PATH).write_text(json.dumps({"policy": info["nexarm_rehearsal"]["segmentation"], "capture_episodes": self.capture_episodes, "segments": self.segments,
                                                          "train_capture_episodes": train_cap, "train_lerobot_episodes": train}, indent=1), encoding="utf-8")
        stats, _ = compute_statistics(root, train, ["observation.state", "action"])
        (root / "meta" / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
        schema = pa.schema([("episode_index", pa.int64()), ("frame_index", pa.int64()), ("index", pa.int64()), ("capture_episode_index", pa.int64()), ("capture_row_index", pa.int64()), ("segment_index", pa.int64()),
                            ("session_id", pa.int64()), ("tick_now_s", pa.float64()), ("state_sample_time_s", pa.float64()), ("complete", pa.bool_()), ("row_sha256", pa.string()), ("cameras_json", pa.string()), ("state_json", pa.string())])
        pq.write_table(pa.table(self.trace, schema=schema), root / TRACE_REL_PATH)
        (root / REJECTIONS_REL_PATH).write_text(json.dumps(self.rejections, indent=1), encoding="utf-8")
        write_stats_record(root, train, "train", generator_name, Path(__file__), {"fps": self.fps, "capture_episodes": n_cap, "lerobot_episodes": n_ep, "train": train, "synthetic": True, "images_stored": True,
                                                                                   "state_source": self.state_source, "segmentation": True, **(parameters or {})})
        self.finalized = True
        return root


# ---------------------------------------------------------------------------- verification
def _image_cell(val: Any) -> tuple[str | None, bytes | None]:
    if isinstance(val, dict):
        p, b = val.get("path"), val.get("bytes")
        return (p if isinstance(p, str) else None), (bytes(b) if isinstance(b, (bytes, bytearray)) else None)
    return None, None


def verify_capture_trace(root: Path, required_roles: tuple[str, ...] | None = None) -> tuple[dict[str, bool], dict[str, Any]]:
    """Fail-closed verification of the row provenance chain (see module docstring). Layered: a dataset that never declared a
    rehearsal and has no trace -> no checks; a declared trace/ledger must be present and readable (FR23-01)."""
    root = Path(root)
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}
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
    seg_policy = reh.get("segmentation") if isinstance(reh.get("segmentation"), dict) else {}
    fps = info.get("fps")
    policy_problems = validate_segmentation_policy(fps, seg_policy.get("period_s"), seg_policy.get("segment_gap_tol_s"), seg_policy.get("tick_jitter_tol_s"))   # FR26-01
    metrics["capture_trace_segment_policy_problems"] = policy_problems
    declared_task = reh.get("task")
    checks["capture_trace_declared_in_info"] = bool(roles) and max_age is not None and isinstance(images_stored, bool) and state_source in ("guarded_follower_samples", "synthetic_vector") \
        and (not images_stored or (bool(role_to_key) and image_shape is not None and reh.get("image_storage") == IMAGE_STORAGE_HF_STRUCT and all(k in feats and feats[k].get("dtype") == "image" for k in role_to_key.values()))) \
        and not policy_problems and isinstance(declared_task, str) and bool(declared_task.strip())
    # data rows (incl. image struct columns)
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
                if not isinstance(rel, str) or not rel.startswith("images/"):
                    img_problems.append(f"row{i}:{role}:trace_image_path_missing")
                    continue
                col_path, col_bytes = _image_cell(data.get(k, {}).get("images", {}).get(key)) if k in data else (None, None)
                if col_path != rel:
                    img_problems.append(f"row{i}:{role}:data_column_path_mismatch:{col_path!r}")
                if col_bytes is None:
                    img_problems.append(f"row{i}:{role}:data_column_bytes_missing")
                elif hashlib.sha256(col_bytes).hexdigest() != sha:
                    img_problems.append(f"row{i}:{role}:data_column_bytes_sha256_mismatch")
                p = root / rel
                if not p.exists():
                    img_problems.append(f"row{i}:{role}:file_missing:{rel}")
                    continue
                file_bytes = p.read_bytes()
                if hashlib.sha256(file_bytes).hexdigest() != sha:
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
    metrics["capture_trace_images"] = {"stored": images_stored, "storage": reh.get("image_storage"), "rows_checked": n_tr if images_stored else 0, "roles": sorted(role_to_key)}
    # state provenance (FR24-01/02 cross-checks)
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
            arm_ts = [p.get("t") for p in arms.values() if isinstance(p, dict)]
            sst = tr["state_sample_time_s"][i]
            if all(isinstance(t_, (int, float)) and math.isfinite(t_) for t_ in arm_ts) and len(arm_ts) == 2:
                if sst is None or not isinstance(sst, (int, float)) or not math.isfinite(sst) or abs(sst - min(arm_ts)) > AGE_TOL_S:
                    st_problems.append(f"row{i}:state_sample_time_not_min_arms_t:stored={sst!r},min={min(arm_ts)}")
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
    # ---- segmentation (round 26): segments.json <-> episodes metadata <-> trace <-> timestamps
    seg_problems: list[str] = []
    sp = root / (seg_policy.get("segments") if isinstance(seg_policy.get("segments"), str) else SEGMENTS_REL_PATH)
    segs_doc: dict | None = None
    try:
        segs_doc = json.loads(sp.read_text(encoding="utf-8"))
        assert isinstance(segs_doc, dict) and isinstance(segs_doc.get("segments"), list)
    except Exception:  # noqa: BLE001
        seg_problems.append("segments_file_missing_or_unreadable")
    ep_meta: dict[int, dict] = {}
    try:
        for f in sorted((root / "meta" / "episodes").rglob("*.parquet")):
            em = pq.read_table(f).to_pydict()
            for j in range(len(em["episode_index"])):
                ep_meta[int(em["episode_index"][j])] = {"from": int(em["dataset_from_index"][j]), "to": int(em["dataset_to_index"][j]), "length": int(em["length"][j])}
    except Exception:  # noqa: BLE001
        seg_problems.append("episodes_metadata_unreadable")
    period, gap_tol, jit_tol = (seg_policy.get("period_s"), seg_policy.get("segment_gap_tol_s"), seg_policy.get("tick_jitter_tol_s")) if not policy_problems else (None, None, None)
    if policy_problems:
        seg_problems.append("segmentation_policy_invalid:" + ";".join(policy_problems))     # FR26-01: an invalid or non-finite policy can never pass
    if segs_doc is not None and period is not None and gap_tol is not None and jit_tol is not None:
        segs = segs_doc["segments"]
        by_le: dict[int, dict] = {}
        for sgm in segs:
            if not isinstance(sgm, dict) or not isinstance(sgm.get("lerobot_episode"), int):
                seg_problems.append("malformed_segment_entry")
                continue
            if sgm["lerobot_episode"] in by_le:
                seg_problems.append(f"duplicate_segment_for_episode:{sgm['lerobot_episode']}")
            by_le[sgm["lerobot_episode"]] = sgm
        trace_eps = sorted(set(k[0] for k in tkeys))
        if set(by_le) != set(trace_eps) or set(by_le) != set(ep_meta):
            seg_problems.append(f"episode_sets_differ:segments={sorted(by_le)},trace={trace_eps},meta={sorted(ep_meta)}")
        order = sorted(by_le.values(), key=lambda s_: (s_.get("capture_episode", -1), s_.get("segment_index", -1)))
        if [s_["lerobot_episode"] for s_ in order] != sorted(by_le):
            seg_problems.append("episode_order_not_by_capture_episode_and_segment")
        rows_by_ep: dict[int, list[int]] = {}
        for i, k in enumerate(tkeys):
            rows_by_ep.setdefault(k[0], []).append(i)
        prev_by_cap: dict[int, dict] = {}
        for le in sorted(by_le):
            sgm = by_le[le]
            idxs = sorted(rows_by_ep.get(le, []), key=lambda i: tkeys[i][1])
            if not idxs:
                seg_problems.append(f"episode{le}:no_trace_rows")
                continue
            gidx = [tkeys[i][2] for i in idxs]
            if sgm.get("row_from") != min(gidx) or sgm.get("row_to") != max(gidx) + 1 or sgm.get("n_rows") != len(idxs):
                seg_problems.append(f"episode{le}:row_range_mismatch:segment=[{sgm.get('row_from')},{sgm.get('row_to')}),trace=[{min(gidx)},{max(gidx) + 1})")
            m = ep_meta.get(le)
            if m is None or m["from"] != sgm.get("row_from") or m["to"] != sgm.get("row_to") or m["length"] != sgm.get("n_rows"):
                seg_problems.append(f"episode{le}:episodes_metadata_mismatch")
            if any(int(tr["capture_episode_index"][i]) != sgm.get("capture_episode") or int(tr["segment_index"][i]) != sgm.get("segment_index") for i in idxs):
                seg_problems.append(f"episode{le}:trace_capture_or_segment_index_mismatch")
            cap_rows = [int(tr["capture_row_index"][i]) for i in idxs]
            if cap_rows != list(range(cap_rows[0], cap_rows[0] + len(cap_rows))) or list(sgm.get("capture_rows", [None, None])) != [cap_rows[0], cap_rows[-1] + 1]:
                seg_problems.append(f"episode{le}:capture_rows_not_contiguous_or_mismatch")
            if sess.get(str(le)) != f"capture_session_{sgm.get('capture_session')}":
                seg_problems.append(f"episode{le}:session_mismatch_with_splits")
            ticks = [tr["tick_now_s"][i] for i in idxs]
            if ticks[0] != sgm.get("tick_start_s") or ticks[-1] != sgm.get("tick_end_s"):
                seg_problems.append(f"episode{le}:tick_bounds_mismatch")
            for j in range(1, len(ticks)):
                if ticks[j] - ticks[j - 1] > period + gap_tol + AGE_TOL_S:
                    seg_problems.append(f"episode{le}:unsplit_gap_inside_segment:{ticks[j] - ticks[j - 1]:.6f}")
                    break
            for j, i in enumerate(idxs):
                if abs((ticks[j] - ticks[0]) - tkeys[i][1] * period) > jit_tol + AGE_TOL_S:
                    seg_problems.append(f"episode{le}:row_timestamp_unfaithful_to_owned_clock:frame={tkeys[i][1]}")
                    break
            prev = prev_by_cap.get(sgm.get("capture_episode"))
            gb = sgm.get("gap_before_s")
            if prev is None:
                if gb is not None or sgm.get("segment_index") != 0:
                    seg_problems.append(f"episode{le}:first_segment_must_have_no_gap_before")
            else:
                real_gap = ticks[0] - prev["tick_end_s"]
                if not isinstance(gb, (int, float)) or abs(gb - real_gap) > AGE_TOL_S or (real_gap <= period + gap_tol - AGE_TOL_S and not str(sgm.get("break_reason", "")).startswith("jitter")):
                    seg_problems.append(f"episode{le}:gap_before_mismatch_or_not_a_break:recorded={gb},real={real_gap:.6f}")
                if sgm.get("segment_index") != prev.get("segment_index", -1) + 1:
                    seg_problems.append(f"episode{le}:segment_index_not_consecutive")
            prev_by_cap[sgm.get("capture_episode")] = sgm
        # FR26-01: the declared segments must be exactly what the declared policy derives from the trace's own tick times
        by_cap_rows: dict[int, list[tuple[int, float]]] = {}
        for i, k in enumerate(tkeys):
            by_cap_rows.setdefault(int(tr["capture_episode_index"][i]), []).append((int(tr["capture_row_index"][i]), tr["tick_now_s"][i]))
        for ce_idx, rows_ in sorted(by_cap_rows.items()):
            rows_.sort()
            ticks_ce = [t_ for _, t_ in rows_]
            if any(t_ is None or not math.isfinite(t_) for t_ in ticks_ce):
                seg_problems.append(f"capture_episode{ce_idx}:non_finite_tick")
                continue
            derived = [[rows_[a][0], rows_[b - 1][0] + 1] for a, b, _ in derive_segments(ticks_ce, period, gap_tol, jit_tol)]
            declared_rows = [list(s_.get("capture_rows", [])) for s_ in order if s_.get("capture_episode") == ce_idx]
            if derived != declared_rows:
                seg_problems.append(f"capture_episode{ce_idx}:segments_not_reproducible_from_policy:derived={derived},declared={declared_rows}")
        caps = segs_doc.get("capture_episodes") if isinstance(segs_doc.get("capture_episodes"), list) else []
        for ce in caps:
            if not isinstance(ce, dict) or sorted(ce.get("lerobot_episodes", [])) != sorted(s_["lerobot_episode"] for s_ in by_le.values() if s_.get("capture_episode") == ce.get("capture_episode")):
                seg_problems.append(f"capture_episode{ce.get('capture_episode') if isinstance(ce, dict) else '?'}:segment_list_mismatch")
            elif isinstance(ce, dict) and ce.get("accepted_rows") != sum(by_le[le].get("n_rows", 0) for le in ce.get("lerobot_episodes", [])):
                seg_problems.append(f"capture_episode{ce.get('capture_episode')}:accepted_rows_mismatch")
    elif segs_doc is not None:
        seg_problems.append("segmentation_policy_not_declared")
    checks["capture_trace_segments_consistent"] = not seg_problems and n_tr > 0
    metrics["capture_trace_segment_problems"] = seg_problems[:10]
    metrics["capture_trace_segments"] = {"lerobot_episodes": len(segs_doc["segments"]) if segs_doc else None, "capture_episodes": len(segs_doc.get("capture_episodes", [])) if segs_doc else None,
                                         "breaks": sum(1 for s_ in (segs_doc["segments"] if segs_doc else []) if isinstance(s_, dict) and s_.get("break_reason"))}
    # ---- task consistency (FR26-02): the single declared rehearsal task must be the task table, every episode's task list and every row's task_index
    task_problems: list[str] = []
    if not isinstance(declared_task, str) or not declared_task.strip():
        task_problems.append("declared_task_missing_or_empty")
    else:
        table: dict[int, str] = {}
        try:
            tt = pq.read_table(root / "meta" / "tasks.parquet")
            names_col = "task" if "task" in tt.column_names else ("__index_level_0__" if "__index_level_0__" in tt.column_names else None)
            idx_col = tt.column("task_index").to_pylist() if "task_index" in tt.column_names else list(range(tt.num_rows))
            if names_col is None:
                task_problems.append("task_table_has_no_task_column")
            else:
                for ti_, name_ in zip(idx_col, tt.column(names_col).to_pylist()):
                    table[int(ti_)] = name_
        except Exception as e:  # noqa: BLE001
            task_problems.append(f"task_table_unreadable:{type(e).__name__}")
        if table and (list(table.values()) != [declared_task] or set(table) != {0}):
            task_problems.append(f"task_table_disagrees_with_declaration:{list(table.values())!r}!={[declared_task]!r}")
        try:
            for f in sorted((root / "meta" / "episodes").rglob("*.parquet")):
                em = pq.read_table(f).to_pydict()
                for j in range(len(em["episode_index"])):
                    if list(em.get("tasks", [[]])[j] or []) != [declared_task]:
                        task_problems.append(f"episode{em['episode_index'][j]}:tasks_disagree_with_declaration:{em.get('tasks', [[]])[j]!r}")
                        break
        except Exception as e:  # noqa: BLE001
            task_problems.append(f"episodes_tasks_unreadable:{type(e).__name__}")
        try:
            for f in files:
                ti_col = pq.read_table(f, columns=["task_index"]).column("task_index").to_pylist()
                bad_ti = sorted({int(x) for x in ti_col if int(x) not in table or table[int(x)] != declared_task})
                if bad_ti:
                    task_problems.append(f"rows_task_index_unresolved_or_not_declared_task:{bad_ti}")
        except Exception as e:  # noqa: BLE001
            task_problems.append(f"data_task_index_unreadable:{type(e).__name__}")
    checks["capture_trace_task_consistent"] = not task_problems
    metrics["capture_trace_task_problems"] = task_problems[:10]
    metrics["capture_trace_task"] = declared_task
    # rejection ledger (per CAPTURE episode)
    try:
        led = json.loads(lp.read_text(encoding="utf-8"))
        assert isinstance(led, dict)
    except Exception:  # noqa: BLE001
        led = None
    rows_per_cap: dict[str, int] = {}
    for i in range(n_tr):
        ce = str(int(tr["capture_episode_index"][i]))
        rows_per_cap[ce] = rows_per_cap.get(ce, 0) + 1
    led_ok = isinstance(led, dict) and set(led) >= set(rows_per_cap)
    n_rej = 0
    if led_ok:
        for e, l in led.items():
            if not isinstance(l, dict) or not isinstance(l.get("rejected"), list) or not isinstance(l.get("offered"), int) or not isinstance(l.get("accepted"), int):
                led_ok = False
                break
            n_rej += len(l["rejected"])
            if l["accepted"] != rows_per_cap.get(e, 0) or l["offered"] != l["accepted"] + len(l["rejected"]) or any(not isinstance(r, dict) or not r.get("reasons") for r in l["rejected"]):
                led_ok = False
    checks["capture_trace_rejections_accounted"] = bool(led_ok)
    metrics["capture_trace_rejections"] = {"capture_episodes": len(led) if isinstance(led, dict) else None, "rejected_ticks": n_rej, "accepted_rows": n_tr}
    return checks, metrics
