"""Camera capture manager (M3, guide section "采集程序的实施要求"), offline-testable with fake devices.

Contract (pure software; nothing here opens a real camera):
  * Stable identity first: every FrameSource carries a non-empty, unique `identity` (e.g. serial / USB path) and a unique
    `role` (zed_left, zed_right, wrist_left, wrist_right). Role <-> identity mapping is recorded, never guessed.
  * Modes are ENUMERATED from the device object and recorded; the selected mode must be one of the enumerated modes.
    Nothing is hard-coded from a nominal pixel count (the 0.5 MP wrist cameras' real width/height/fps/format are unknown).
  * Three clocks per frame: the device/driver sample time (if the source provides one), the host monotonic receive time
    (owned clock) and the host wall time. Device->host offset is ESTIMATED (median of receive - device time) and labelled
    as such: it never proves exposure synchronisation.
  * No hardware trigger exists between the ZED Mini (one stereo device: left/right share a device clock) and the two
    wrist cameras; equal fps does not prove synchronisation. The manager declares sync groups from configuration and
    reports cross-group skew as a measurement, not as an alignment guarantee.
  * Frame accounting by driver sequence number: gaps = drops, repeated or backwards sequence = duplicate/out-of-order
    (counted and REJECTED: a repeated stale frame is never re-stamped as new), non-monotonic device time flagged.
  * Selection for a control tick: newest frame per source whose age (now - receive time) <= max_age_s; missing or stale
    sources are reported as None with a reason; image-state skew = receive time - state sample time. Ages and skews feed
    P50/P95 statistics for the acceptance report (effective fps, drops, age P50/P95, skew P50/P95 per source).
"""
from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

REQUIRED_MODE_KEYS = ("width", "height", "fps", "pixel_format")


@dataclass(frozen=True)
class Frame:
    seq: int                       # driver / device sequence number (monotonic per source when nothing is lost)
    payload: Any                   # image buffer (opaque here)
    device_time_s: float | None    # device/driver timestamp in the device's clock domain, None if the driver has none
    host_time_s: float | None = None   # driver-provided arrival time in the HOST monotonic domain (if the driver stamps frames); else the poll time is used


@dataclass(frozen=True)
class ReceivedFrame:
    role: str
    identity: str
    seq: int
    device_time_s: float | None
    host_monotonic_s: float
    host_wall_s: float
    payload: Any = field(repr=False, default=None)


class FrameSource(Protocol):
    identity: str
    role: str

    def enumerate_modes(self) -> Sequence[Mapping[str, Any]]: ...
    def open(self, mode: Mapping[str, Any]) -> None: ...
    def close(self) -> None: ...
    def read(self) -> Frame | None: ...   # non-blocking: OLDEST unread frame (driver queue), or None; poll() drains the queue


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_mode(mode: Any) -> str | None:
    if not isinstance(mode, Mapping):
        return "mode_not_a_mapping"
    for k in REQUIRED_MODE_KEYS:
        if k not in mode:
            return f"mode_missing:{k}"
    for k in ("width", "height"):
        if not isinstance(mode[k], int) or isinstance(mode[k], bool) or mode[k] <= 0:
            return f"mode_{k}_not_positive_int"
    if not _num(mode["fps"]) or mode["fps"] <= 0:
        return "mode_fps_not_positive"
    if not isinstance(mode["pixel_format"], str) or not mode["pixel_format"]:
        return "mode_pixel_format_not_str"
    return None


def _same_mode(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return all(a.get(k) == b.get(k) for k in REQUIRED_MODE_KEYS)


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(p / 100.0 * (len(s) - 1)))))
    return s[k]


@dataclass
class SourceStats:
    identity: str
    role: str
    sync_group: str
    frames: int = 0
    drops: int = 0
    duplicates_or_out_of_order: int = 0
    device_time_non_monotonic: int = 0
    first_host_time: float | None = None
    last_host_time: float | None = None
    last_seq: int | None = None
    last_device_time: float | None = None
    offsets: list[float] = field(default_factory=list)    # host_monotonic - device_time (same units assumed; estimate only)
    ages: list[float] = field(default_factory=list)
    skews: list[float] = field(default_factory=list)
    stale_selections: int = 0
    missing_selections: int = 0

    def effective_fps(self) -> float | None:
        if self.frames < 2 or self.first_host_time is None or self.last_host_time is None or self.last_host_time <= self.first_host_time:
            return None
        return (self.frames - 1) / (self.last_host_time - self.first_host_time)

    def as_dict(self) -> dict:
        return {
            "identity": self.identity, "role": self.role, "sync_group": self.sync_group, "frames": self.frames, "drops": self.drops,
            "duplicates_or_out_of_order_rejected": self.duplicates_or_out_of_order, "device_time_non_monotonic": self.device_time_non_monotonic,
            "effective_fps": self.effective_fps(), "age_p50_s": _pct(self.ages, 50), "age_p95_s": _pct(self.ages, 95), "age_max_s": max(self.ages) if self.ages else None,
            "image_state_skew_p50_s": _pct([abs(v) for v in self.skews], 50), "image_state_skew_p95_s": _pct([abs(v) for v in self.skews], 95),
            "device_to_host_offset_estimate_s": statistics.median(self.offsets) if self.offsets else None,
            "offset_note": "median(host_receive - device_time); an ESTIMATE of the clock-domain offset, not proof of exposure synchronisation",
            "stale_selections": self.stale_selections, "missing_selections": self.missing_selections,
        }


class CaptureManager:
    def __init__(self, sources: Sequence[FrameSource], sync_groups: Mapping[str, Sequence[str]], clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], float] = time.time, offset_window: int = 200):
        if not sources:
            raise ValueError("at least one source")
        ids = [getattr(s, "identity", None) for s in sources]
        roles = [getattr(s, "role", None) for s in sources]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"source identities must be non-empty and unique: {ids}")
        if any(not isinstance(r, str) or not r for r in roles) or len(set(roles)) != len(roles):
            raise ValueError(f"source roles must be non-empty and unique: {roles}")
        group_of: dict[str, str] = {}
        for g, members in sync_groups.items():
            for r in members:
                if r in group_of:
                    raise ValueError(f"role {r} in two sync groups")
                group_of[r] = g
        for r in roles:
            if r not in group_of:
                raise ValueError(f"role {r} has no declared sync group (declare singletons explicitly: no hardware trigger between devices)")
        if not isinstance(offset_window, int) or offset_window <= 0:
            raise ValueError("offset_window must be a positive int")
        self.sources = {s.role: s for s in sources}
        self.sync_groups = {g: list(m) for g, m in sync_groups.items()}
        self.clock, self.wall_clock, self.offset_window = clock, wall_clock, offset_window
        self.stats = {s.role: SourceStats(s.identity, s.role, group_of[s.role]) for s in sources}
        self.modes: dict[str, dict] = {}
        self.latest: dict[str, ReceivedFrame | None] = {s.role: None for s in sources}
        self.events: list[dict] = []
        self.opened = False
        self._last_tick_t: float | None = None

    # ------------------------------------------------------------------ open / close
    def open_all(self, select_mode: Callable[[str, Sequence[Mapping[str, Any]]], Mapping[str, Any]]) -> dict:
        """Enumerate each device's modes, let `select_mode(role, modes)` choose one OF THEM, open. Records everything."""
        if self.opened:
            raise RuntimeError("already open")
        for role, src in self.sources.items():
            modes = list(src.enumerate_modes())
            if not modes:
                raise ValueError(f"{role} ({src.identity}): device enumerated no modes")
            bad = [validate_mode(m) for m in modes]
            if any(bad):
                raise ValueError(f"{role} ({src.identity}): invalid enumerated mode: {bad}")
            chosen = select_mode(role, modes)
            why = validate_mode(chosen)
            if why is not None or not any(_same_mode(chosen, m) for m in modes):
                raise ValueError(f"{role} ({src.identity}): selected mode {chosen} is not one of the enumerated modes (never hard-code a mode)")
            src.open(chosen)
            self.modes[role] = {"identity": src.identity, "enumerated": [dict(m) for m in modes], "selected": {k: chosen[k] for k in REQUIRED_MODE_KEYS}}
            self.events.append({"t": self.clock(), "kind": "opened", "role": role, "identity": src.identity, "mode": self.modes[role]["selected"]})
        self.opened = True
        return dict(self.modes)

    def close_all(self) -> None:
        for role, src in self.sources.items():
            try:
                src.close()
            except Exception as e:  # noqa: BLE001
                self.events.append({"t": self.clock(), "kind": "close_error", "role": role, "error": type(e).__name__})
        self.opened = False

    # ------------------------------------------------------------------ polling
    def poll(self, max_frames_per_source: int = 64) -> dict[str, ReceivedFrame | None]:
        """Drain every source's driver queue (non-blocking, oldest first). Accounts drops / duplicates per frame; rejected
        frames never replace `latest`. Returns the last ACCEPTED frame per source in this poll (None if none)."""
        if not self.opened:
            raise RuntimeError("poll before open_all")
        out: dict[str, ReceivedFrame | None] = {role: None for role in self.sources}
        for role, src in self.sources.items():
            for _ in range(max_frames_per_source):
                fr = src.read()
                if fr is None:
                    break
                rec = self._ingest(role, src, fr)
                if rec is not None:
                    out[role] = rec
        return out

    def _ingest(self, role: str, src: Any, fr: Frame) -> ReceivedFrame | None:
        st = self.stats[role]
        if True:
            now = float(self.clock())
            t_wall = float(self.wall_clock())
            t_host = now
            if fr.host_time_s is not None:
                if not _num(fr.host_time_s) or fr.host_time_s > now + 1e-9 or (st.last_host_time is not None and fr.host_time_s < st.last_host_time):
                    self.events.append({"t": now, "kind": "driver_host_time_rejected", "role": role, "value": repr(fr.host_time_s), "now": now})
                else:
                    t_host = float(fr.host_time_s)      # driver stamped the arrival in the host monotonic domain
            if not isinstance(fr.seq, int) or isinstance(fr.seq, bool):
                self.events.append({"t": t_host, "kind": "bad_seq", "role": role, "seq": repr(fr.seq)})
                st.duplicates_or_out_of_order += 1
                return None
            if st.last_seq is not None:
                if fr.seq <= st.last_seq:
                    st.duplicates_or_out_of_order += 1
                    self.events.append({"t": t_host, "kind": "duplicate_or_out_of_order_rejected", "role": role, "seq": fr.seq, "last_seq": st.last_seq})
                    return None
                gap = fr.seq - st.last_seq - 1
                if gap > 0:
                    st.drops += gap
                    self.events.append({"t": t_host, "kind": "drop", "role": role, "missing": gap, "after_seq": st.last_seq})
            if fr.device_time_s is not None:
                if not _num(fr.device_time_s):
                    self.events.append({"t": t_host, "kind": "device_time_invalid", "role": role, "value": repr(fr.device_time_s)})
                    st.duplicates_or_out_of_order += 1
                    return None
                if st.last_device_time is not None and fr.device_time_s <= st.last_device_time:
                    st.device_time_non_monotonic += 1
                    self.events.append({"t": t_host, "kind": "device_time_non_monotonic", "role": role, "device_time": fr.device_time_s, "last": st.last_device_time})
                st.last_device_time = fr.device_time_s
                st.offsets.append(t_host - fr.device_time_s)
                if len(st.offsets) > self.offset_window:
                    del st.offsets[0]
            rec = ReceivedFrame(role, src.identity, fr.seq, fr.device_time_s, t_host, t_wall, fr.payload)
            st.frames += 1
            st.last_seq = fr.seq
            st.first_host_time = t_host if st.first_host_time is None else st.first_host_time
            st.last_host_time = t_host
            self.latest[role] = rec
            return rec

    # ------------------------------------------------------------------ selection for a control tick
    def select_for_tick(self, state_sample_time_s: float | None, max_age_s: float, max_skew_s: float | None = None) -> dict:
        """Newest frame per source with age <= max_age_s (age measured against the owned clock NOW). Never fabricates:
        stale/missing sources come back as None with a reason. Records ages and image-state skews for the report."""
        if not _num(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be a finite positive number")
        now = float(self.clock())
        if self._last_tick_t is not None and now < self._last_tick_t:
            raise RuntimeError(f"owned clock went backwards: {now} < {self._last_tick_t}")
        self._last_tick_t = now
        chosen: dict[str, dict] = {}
        complete = True
        for role, rec in self.latest.items():
            st = self.stats[role]
            if rec is None:
                st.missing_selections += 1
                chosen[role] = {"frame": None, "reason": "no_frame_received"}
                complete = False
                continue
            age = now - rec.host_monotonic_s
            if age < 0:
                chosen[role] = {"frame": None, "reason": f"receive_time_in_future:{age}"}
                complete = False
                continue
            if age > max_age_s:
                st.stale_selections += 1
                chosen[role] = {"frame": None, "reason": f"stale:age={age:.4f}>{max_age_s}", "age_s": age, "seq": rec.seq}
                complete = False
                continue
            st.ages.append(age)
            entry = {"frame": rec, "age_s": age, "seq": rec.seq, "sync_group": st.sync_group}
            if state_sample_time_s is not None and _num(state_sample_time_s):
                skew = rec.host_monotonic_s - state_sample_time_s
                st.skews.append(skew)
                entry["image_state_skew_s"] = skew
                if max_skew_s is not None and abs(skew) > max_skew_s:
                    entry["skew_exceeds"] = True
                    complete = False
            chosen[role] = entry
        groups = {}
        for g, members in self.sync_groups.items():
            ts = [chosen[m]["frame"].host_monotonic_s for m in members if m in chosen and chosen[m].get("frame") is not None]
            groups[g] = {"members": members, "receive_spread_s": (max(ts) - min(ts)) if len(ts) > 1 else 0.0}
        cross = [v["frame"].host_monotonic_s for v in chosen.values() if v.get("frame") is not None]
        return {"now_s": now, "complete": complete, "sources": chosen, "sync_groups": groups,
                "cross_group_receive_spread_s": (max(cross) - min(cross)) if len(cross) > 1 else 0.0,
                "sync_note": "receive-time spread only; no hardware trigger between sync groups, exposure alignment is NOT proven"}

    # ------------------------------------------------------------------ report
    def report(self) -> dict:
        return {
            "sources": {role: st.as_dict() for role, st in self.stats.items()},
            "modes": self.modes,
            "sync_groups": self.sync_groups,
            "sync_statement": "ZED Mini left/right share one device; no external hardware trigger links the ZED and the wrist cameras; equal fps does not prove synchronisation; all alignment figures are receive-time measurements",
            "events": list(self.events),
            "hardware_connected": False if all(getattr(s, "is_fake", False) for s in self.sources.values()) else None,
        }


# ============================================================================= fake device for tests / offline rehearsal
@dataclass
class ScheduledFrame:
    available_at_s: float          # host monotonic time at which the driver makes the frame readable
    seq: int
    device_time_s: float | None
    payload: Any = None


class FakeFrameSource:
    """Deterministic fake camera: frames become readable at scheduled host times; seq gaps model drops, repeated seq model
    driver duplicates, a stalled schedule models a frozen camera. Never touches hardware."""

    is_fake = True

    def __init__(self, identity: str, role: str, modes: Sequence[Mapping[str, Any]], schedule: Sequence[ScheduledFrame], clock: Callable[[], float]):
        self.identity, self.role = identity, role
        self._modes = [dict(m) for m in modes]
        self._schedule = sorted(schedule, key=lambda f: f.available_at_s)
        self._clock = clock
        self._cursor = 0
        self.opened_mode: dict | None = None
        self.closed = False

    def enumerate_modes(self) -> Sequence[Mapping[str, Any]]:
        return list(self._modes)

    def open(self, mode: Mapping[str, Any]) -> None:
        self.opened_mode = dict(mode)

    def close(self) -> None:
        self.closed = True

    def read(self) -> Frame | None:
        """Driver queue semantics: the OLDEST frame that has become available, stamped with its arrival time (host domain)."""
        if self.opened_mode is None:
            raise RuntimeError("read before open")
        now = self._clock()
        if self._cursor < len(self._schedule) and self._schedule[self._cursor].available_at_s <= now:
            f = self._schedule[self._cursor]
            self._cursor += 1
            return Frame(f.seq, f.payload, f.device_time_s, host_time_s=f.available_at_s)
        return None


def regular_schedule(start_s: float, fps: float, n: int, device_offset_s: float = 0.0, drop_seqs: Sequence[int] = (), duplicate_seqs: Sequence[int] = (), jitter: Callable[[int], float] | None = None) -> list[ScheduledFrame]:
    """n frames at `fps` from start_s; seqs in drop_seqs are omitted (driver loss), seqs in duplicate_seqs are delivered twice."""
    out = []
    for i in range(n):
        if i in drop_seqs:
            continue
        t = start_s + i / fps + (jitter(i) if jitter else 0.0)
        dev_t = t - device_offset_s
        out.append(ScheduledFrame(t, i, dev_t, payload=("img", i)))
        if i in duplicate_seqs:
            out.append(ScheduledFrame(t + 0.3 / fps, i, dev_t, payload=("img", i)))
    return out
