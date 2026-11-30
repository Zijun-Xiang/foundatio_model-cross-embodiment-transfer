"""Camera capture manager (M3, guide section "采集程序的实施要求"), offline-testable with fake devices. Round 12 + round 15 (FR12-01/02).

Contract (pure software; nothing here opens a real camera):
  * Stable identity first: every FrameSource carries a non-empty, unique `identity` (e.g. serial / USB path) and a unique
    `role` (zed_left, zed_right, wrist_left, wrist_right). Role <-> identity mapping is recorded, never guessed.
  * Modes are ENUMERATED from the device object and recorded; the selected mode must be one of the enumerated modes.
    Nothing is hard-coded from a nominal pixel count (the 0.5 MP wrist cameras' real width/height/fps/format are unknown).
  * Session lifecycle (FR12-02): open_all() is transactional (every device is enumerated and its mode validated BEFORE any
    device is opened; a failure while opening rolls back the already-opened devices and reports what could not be closed).
    close_all() revokes selection eligibility at once: the latest frames and the per-source sequence/time baselines are
    cleared and the session id advances, so a reopened device may start at seq 0 and an old-session frame can never be
    selected again. A device whose close() raised stays in `unclosed` and close_all() retries it.
  * Three clocks per frame: the device/driver sample time (if the source provides one), the host monotonic receive time
    and the host wall time. Receive-time provenance is explicit (FR12-01): "driver" when the driver stamps the arrival in
    the host monotonic domain and the stamp is finite, not in the future and not before the previous accepted frame;
    "poll" when the driver gives no stamp (queue latency unknown: the age then measures the poll, not the exposure).
    A driver stamp that IS given but invalid (non-finite / future / backwards) REJECTS the frame: it never becomes
    `latest`, never gets re-stamped with the poll time.
  * Device->host offset is ESTIMATED (median of receive - device time) and labelled as such: it never proves exposure
    synchronisation. No hardware trigger exists between the ZED Mini (one stereo device) and the two wrist cameras; sync
    groups are declared from configuration and cross-group skew is reported as a measurement.
  * Frame accounting by driver sequence number: gaps = drops, repeated or backwards sequence = duplicate/out-of-order
    (counted and REJECTED), non-monotonic device time flagged.
  * select_for_tick() validates its inputs first (owned clock finite and non-decreasing, max_age finite positive, an
    explicitly supplied state time finite, an explicitly supplied max_skew finite positive) and raises on an invalid one
    instead of returning a complete bundle; it requires an open session. Stale/missing sources are None with a reason.
  * Owned-clock high-water mark (FR15-01): EVERY owned-clock read used for attribution (open, every ingest, every selection)
    must be finite and not below the highest value seen so far; a rollback raises and nothing is re-labelled fresh.
  * Session attribution boundary (FR15-02): the session (generation) is captured BEFORE each src.read() and re-checked after
    it returns: a read that started in an earlier session, or returned after a close/reopen, is discarded. A driver stamp
    earlier than the session's open time is rejected (frame from before this session). Frames WITHOUT a driver stamp are
    attributable to the session only when the source declares queue isolation (a flush() that was called at open); otherwise
    they are ingested as `queue_isolation="unverified"` and can never make a selection complete.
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
    host_time_s: float | None = None   # driver-provided arrival time in the HOST monotonic domain, None if the driver has none


@dataclass(frozen=True)
class ReceivedFrame:
    role: str
    identity: str
    session_id: int
    seq: int
    device_time_s: float | None
    host_monotonic_s: float
    host_wall_s: float
    time_provenance: str           # "driver" | "poll"
    queue_isolation: str = "verified"   # "verified" (driver stamp after session open, or flushed queue) | "unverified" (no stamp, no flush contract)
    payload: Any = field(repr=False, default=None)


class FrameSource(Protocol):
    identity: str
    role: str

    def enumerate_modes(self) -> Sequence[Mapping[str, Any]]: ...
    def open(self, mode: Mapping[str, Any]) -> None: ...
    def close(self) -> None: ...
    def read(self) -> Frame | None: ...   # non-blocking: OLDEST unread frame (driver queue), or None; poll() drains the queue
    # optional flush(): discards every frame already queued by the driver (called right after open(): queue isolation contract)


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
    invalid_driver_stamp_rejected: int = 0
    pre_session_stamp_rejected: int = 0
    cross_session_read_discarded: int = 0
    unverified_queue_frames: int = 0
    poll_attributed_frames: int = 0
    device_time_non_monotonic: int = 0
    first_host_time: float | None = None
    last_host_time: float | None = None
    last_seq: int | None = None
    last_device_time: float | None = None
    offsets: list[float] = field(default_factory=list)
    ages: list[float] = field(default_factory=list)
    skews: list[float] = field(default_factory=list)
    stale_selections: int = 0
    missing_selections: int = 0

    def reset_session_baselines(self) -> None:
        """Called on close: ordering/time baselines belong to the session; cumulative counters stay for the report."""
        self.last_seq = None
        self.last_host_time = None
        self.last_device_time = None
        self.offsets = []

    def effective_fps(self) -> float | None:
        if self.frames < 2 or self.first_host_time is None or self.last_host_time is None or self.last_host_time <= self.first_host_time:
            return None
        return (self.frames - 1) / (self.last_host_time - self.first_host_time)

    def as_dict(self) -> dict:
        return {
            "identity": self.identity, "role": self.role, "sync_group": self.sync_group, "frames": self.frames, "drops": self.drops,
            "duplicates_or_out_of_order_rejected": self.duplicates_or_out_of_order, "invalid_driver_stamp_rejected": self.invalid_driver_stamp_rejected,
            "pre_session_stamp_rejected": self.pre_session_stamp_rejected, "cross_session_read_discarded": self.cross_session_read_discarded,
            "unverified_queue_frames": self.unverified_queue_frames, "poll_attributed_frames": self.poll_attributed_frames, "device_time_non_monotonic": self.device_time_non_monotonic,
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
        self.session_id = 0
        self._open_roles: set[str] = set()       # devices we believe hold a resource
        self.unclosed: dict[str, str] = {}        # role -> last close error (retry with close_all)
        self._last_tick_t: float | None = None
        self._hwm: float | None = None            # owned-clock high-water mark over every attribution read (FR15-01)
        self._session_open_t: float | None = None
        self._flushed: set[str] = set()           # roles whose queue isolation was verified at open (flush() called)
        self._active = False

    @property
    def opened(self) -> bool:
        return self._active

    # ------------------------------------------------------------------ helpers
    def _now(self) -> float:
        """Owned clock read for attribution: finite and never below the high-water mark of every earlier attribution read."""
        t = self.clock()
        if not _num(t):
            raise RuntimeError(f"owned clock returned a non-finite value: {t!r}")
        if self._hwm is not None and t < self._hwm:
            raise RuntimeError(f"owned clock went backwards: {t} < high-water mark {self._hwm}")
        self._hwm = float(t)
        return float(t)

    def _log(self, kind: str, **kw) -> None:
        try:
            t = float(self.clock())
        except Exception:  # noqa: BLE001
            t = float("nan")
        self.events.append({"t": t, "kind": kind, **kw})

    # ------------------------------------------------------------------ open / close (FR12-02)
    def open_all(self, select_mode: Callable[[str, Sequence[Mapping[str, Any]]], Mapping[str, Any]]) -> dict:
        """Enumerate + validate + select for EVERY device first, then open them; a failure rolls the opened ones back."""
        if self._active:
            raise RuntimeError("already open")
        if self.unclosed:
            raise RuntimeError(f"devices from the previous session are still unclosed: {self.unclosed}; call close_all() again")
        plan: dict[str, dict] = {}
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
            plan[role] = {"identity": src.identity, "enumerated": [dict(m) for m in modes], "selected": {k: chosen[k] for k in REQUIRED_MODE_KEYS}}
        self.session_id += 1
        self._session_open_t = self._now()                  # attribution boundary: driver stamps before this instant belong to no session of ours
        self._flushed = set()
        for st in self.stats.values():
            st.reset_session_baselines()
        self.latest = {r: None for r in self.sources}
        opened_now: list[str] = []
        for role, src in self.sources.items():
            try:
                self._open_roles.add(role)                 # assume the resource may be held from the moment we call open()
                src.open(plan[role]["selected"])
                opened_now.append(role)
                fl = getattr(src, "flush", None)
                if callable(fl):
                    fl()                                   # queue isolation: everything the driver queued before now is discarded
                    self._flushed.add(role)
                    self._log("queue_flushed_on_open", role=role, session_id=self.session_id)
                else:
                    self._log("queue_isolation_unverified", role=role, session_id=self.session_id, note="source offers no flush(): unstamped frames stay unverified")
                self._log("opened", role=role, identity=src.identity, mode=plan[role]["selected"], session_id=self.session_id)
            except Exception as e:  # noqa: BLE001
                self._log("open_failed", role=role, identity=src.identity, error=type(e).__name__)
                failed = self._close_roles(list(self._open_roles))
                self._active = False
                raise RuntimeError(f"open_all failed at {role} ({type(e).__name__}); rolled back {opened_now}; still unclosed: {failed}") from e
        self.modes = plan
        self._active = True
        return dict(self.modes)

    def _close_roles(self, roles: list[str]) -> dict[str, str]:
        failed: dict[str, str] = {}
        for role in roles:
            try:
                self.sources[role].close()
                self._open_roles.discard(role)
                self.unclosed.pop(role, None)
                self._log("closed", role=role)
            except Exception as e:  # noqa: BLE001
                failed[role] = type(e).__name__
                self.unclosed[role] = type(e).__name__
                self._log("close_error", role=role, error=type(e).__name__)
        return failed

    def close_all(self) -> dict[str, str]:
        """Revoke selection eligibility immediately, clear frames and baselines, close every held device.
        Returns {role: error} for devices still unclosed (call again to retry)."""
        self._active = False
        self.latest = {r: None for r in self.sources}
        for st in self.stats.values():
            st.reset_session_baselines()
        failed = self._close_roles(list(self._open_roles))
        self._log("session_closed", session_id=self.session_id, unclosed=dict(failed))
        return failed

    # ------------------------------------------------------------------ polling
    def poll(self, max_frames_per_source: int = 64) -> dict[str, ReceivedFrame | None]:
        """Drain every source's driver queue (non-blocking, oldest first). Accounts drops / duplicates / invalid stamps per
        frame; rejected frames never replace `latest`. Returns the last ACCEPTED frame per source in this poll."""
        if not self._active:
            raise RuntimeError("poll before open_all / after close_all")
        self._now()                                             # FR15-01: every poll checks the owned clock against the high-water mark, frames or not
        out: dict[str, ReceivedFrame | None] = {role: None for role in self.sources}
        for role, src in self.sources.items():
            for _ in range(max_frames_per_source):
                gen0 = self.session_id                      # FR15-02: the read belongs to the session it STARTED in
                fr = src.read()
                if fr is None:
                    break
                if self.session_id != gen0 or not self._active:
                    self.stats[role].cross_session_read_discarded += 1
                    self._log("cross_session_read_discarded", role=role, started_in_session=gen0, now_session=self.session_id, active=self._active)
                    return out                               # the session ended under this poll: publish nothing more from it (the next poll serves the new session)
                rec = self._ingest(role, src, fr, gen0)
                if rec is not None:
                    out[role] = rec
        return out

    def _ingest(self, role: str, src: Any, fr: Frame, gen0: int) -> ReceivedFrame | None:
        st = self.stats[role]
        now = self._now()
        t_wall = float(self.wall_clock())
        isolation = "verified"
        if fr.host_time_s is None:
            t_host, provenance = now, "poll"
            if role not in self._flushed:
                isolation = "unverified"                   # no stamp and no flush contract: cannot prove the frame belongs to this session
        elif not _num(fr.host_time_s) or fr.host_time_s > now + 1e-9 or (st.last_host_time is not None and fr.host_time_s < st.last_host_time):
            st.invalid_driver_stamp_rejected += 1
            self._log("invalid_driver_stamp_rejected", role=role, seq=repr(fr.seq), value=repr(fr.host_time_s), now=now, last_host_time=st.last_host_time)
            return None                                   # FR12-01: an explicitly invalid stamp is never re-stamped as fresh
        elif self._session_open_t is not None and (fr.host_time_s < self._session_open_t or (fr.host_time_s == self._session_open_t and role not in self._flushed)):
            st.pre_session_stamp_rejected += 1
            self._log("pre_session_stamp_rejected", role=role, seq=repr(fr.seq), stamp=fr.host_time_s, session_open_t=self._session_open_t, flushed=role in self._flushed)
            return None                                   # FR15-02/FR18-01: stamped before this session opened, or AT the open instant without a queue-isolation proof (equal stamps cannot separate old from new)
        else:
            t_host, provenance = float(fr.host_time_s), "driver"
        if not isinstance(fr.seq, int) or isinstance(fr.seq, bool):
            self._log("bad_seq", role=role, seq=repr(fr.seq))
            st.duplicates_or_out_of_order += 1
            return None
        if st.last_seq is not None:
            if fr.seq <= st.last_seq:
                st.duplicates_or_out_of_order += 1
                self._log("duplicate_or_out_of_order_rejected", role=role, seq=fr.seq, last_seq=st.last_seq)
                return None
            gap = fr.seq - st.last_seq - 1
            if gap > 0:
                st.drops += gap
                self._log("drop", role=role, missing=gap, after_seq=st.last_seq)
        if fr.device_time_s is not None:
            if not _num(fr.device_time_s):
                self._log("device_time_invalid", role=role, value=repr(fr.device_time_s))
                st.duplicates_or_out_of_order += 1
                return None
            if st.last_device_time is not None and fr.device_time_s <= st.last_device_time:
                st.device_time_non_monotonic += 1
                self._log("device_time_non_monotonic", role=role, device_time=fr.device_time_s, last=st.last_device_time)
            st.last_device_time = fr.device_time_s
            st.offsets.append(t_host - fr.device_time_s)
            if len(st.offsets) > self.offset_window:
                del st.offsets[0]
        rec = ReceivedFrame(role, src.identity, gen0, fr.seq, fr.device_time_s, t_host, t_wall, provenance, isolation, fr.payload)
        st.frames += 1
        if provenance == "poll":
            st.poll_attributed_frames += 1
        if isolation == "unverified":
            st.unverified_queue_frames += 1
        st.last_seq = fr.seq
        st.first_host_time = t_host if st.first_host_time is None else st.first_host_time
        st.last_host_time = t_host
        self.latest[role] = rec
        return rec

    # ------------------------------------------------------------------ selection for a control tick
    def select_for_tick(self, state_sample_time_s: float | None, max_age_s: float, max_skew_s: float | None = None) -> dict:
        """Newest frame per source with age <= max_age_s against the owned clock NOW. Inputs are validated first (an explicitly
        supplied NaN/Inf raises; a missing state time only disables the skew measurement). Requires an open session."""
        if not self._active:
            raise RuntimeError("select_for_tick without an open session")
        if not _num(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be a finite positive number")
        if state_sample_time_s is not None and not _num(state_sample_time_s):
            raise ValueError(f"state_sample_time_s must be finite when given: {state_sample_time_s!r}")
        if max_skew_s is not None and (not _num(max_skew_s) or max_skew_s <= 0):
            raise ValueError(f"max_skew_s must be a finite positive number when given: {max_skew_s!r}")
        now = self._now()
        self._last_tick_t = now
        chosen: dict[str, dict] = {}
        complete = True
        for role, rec in self.latest.items():
            st = self.stats[role]
            if rec is None or rec.session_id != self.session_id:
                st.missing_selections += 1
                chosen[role] = {"frame": None, "reason": "no_frame_received_in_this_session"}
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
            entry = {"frame": rec, "age_s": age, "seq": rec.seq, "sync_group": st.sync_group, "time_provenance": rec.time_provenance, "queue_isolation": rec.queue_isolation,
                     "age_basis": "driver arrival stamp (host monotonic)" if rec.time_provenance == "driver" else "poll time: queue latency unknown, NOT exposure freshness"}
            if rec.queue_isolation == "unverified":
                entry["reason"] = "unverified_queue_attribution: no driver stamp and the source declared no flush(); frame may predate this session"
                complete = False
            if state_sample_time_s is not None:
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
        return {"now_s": now, "session_id": self.session_id, "session_open_t": self._session_open_t, "complete": complete, "sources": chosen, "sync_groups": groups,
                "cross_group_receive_spread_s": (max(cross) - min(cross)) if len(cross) > 1 else 0.0,
                "sync_note": "receive-time spread only; no hardware trigger between sync groups, exposure alignment is NOT proven"}

    # ------------------------------------------------------------------ report
    def report(self) -> dict:
        return {
            "sources": {role: st.as_dict() for role, st in self.stats.items()},
            "modes": self.modes, "session_id": self.session_id, "open": self._active, "unclosed": dict(self.unclosed),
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
    host_stamp: Any = "auto"       # "auto" -> available_at_s; None -> driver gives no stamp; any other value -> that stamp (for invalid-stamp tests)


class FakeFrameSource:
    """Deterministic fake camera: frames become readable at scheduled host times; seq gaps model drops, repeated seq model
    driver duplicates, a stalled schedule models a frozen camera. Strict: read() on a closed device raises; open/close
    failures can be injected. Never touches hardware."""

    is_fake = True

    def __init__(self, identity: str, role: str, modes: Sequence[Mapping[str, Any]], schedule: Sequence[ScheduledFrame], clock: Callable[[], float],
                 fail_open: Exception | None = None, fail_close: Exception | None = None, has_flush: bool = True, read_hook: Callable[[], None] | None = None):
        self.identity, self.role = identity, role
        self.read_hook = read_hook                 # one-shot callback run INSIDE read() before it returns (in-flight boundary tests)
        if not has_flush:
            self.flush = None  # type: ignore[assignment]
        self._modes = [dict(m) for m in modes]
        self._schedule = sorted(schedule, key=lambda f: f.available_at_s)
        self._clock = clock
        self._cursor = 0
        self.opened_mode: dict | None = None
        self.is_open = False
        self.calls: list[str] = []
        self.fail_open, self.fail_close = fail_open, fail_close

    def enumerate_modes(self) -> Sequence[Mapping[str, Any]]:
        self.calls.append("enumerate")
        return list(self._modes)

    def open(self, mode: Mapping[str, Any]) -> None:
        self.calls.append("open")
        if self.fail_open is not None:
            e, self.fail_open = self.fail_open, None
            raise e
        self.opened_mode = dict(mode)
        self.is_open = True

    def close(self) -> None:
        self.calls.append("close")
        if self.fail_close is not None:
            e, self.fail_close = self.fail_close, None
            raise e
        self.is_open = False

    def flush(self) -> None:
        """Discard every frame the driver has queued up to now (queue isolation at open)."""
        self.calls.append("flush")
        now = self._clock()
        # FR18-01: everything already queued (readable) at the instant of the call is discarded, INCLUDING frames whose
        # available_at equals now; a frame appended after the flush (extend) is causally new even with the same clock value
        while self._cursor < len(self._schedule) and self._schedule[self._cursor].available_at_s <= now:
            self._cursor += 1

    def extend(self, schedule: Sequence[ScheduledFrame]) -> None:
        """Append frames (e.g. a new session starting again at seq 0)."""
        self._schedule = self._schedule[: self._cursor] + sorted(list(self._schedule[self._cursor:]) + list(schedule), key=lambda f: f.available_at_s)

    def read(self) -> Frame | None:
        if not self.is_open:
            raise RuntimeError("read on a closed device")
        now = self._clock()
        if self._cursor < len(self._schedule) and self._schedule[self._cursor].available_at_s <= now:
            f = self._schedule[self._cursor]
            self._cursor += 1
            stamp = f.available_at_s if f.host_stamp == "auto" else f.host_stamp
            if self.read_hook is not None:
                hook, self.read_hook = self.read_hook, None
                hook()                                     # e.g. close_all()/open_all() while this read is outstanding
            return Frame(f.seq, f.payload, f.device_time_s, host_time_s=stamp)
        return None


def regular_schedule(start_s: float, fps: float, n: int, device_offset_s: float = 0.0, drop_seqs: Sequence[int] = (), duplicate_seqs: Sequence[int] = (), jitter: Callable[[int], float] | None = None, seq0: int = 0) -> list[ScheduledFrame]:
    """n frames at `fps` from start_s; seqs in drop_seqs are omitted (driver loss), seqs in duplicate_seqs are delivered twice."""
    out = []
    for i in range(n):
        if i in drop_seqs:
            continue
        t = start_s + i / fps + (jitter(i) if jitter else 0.0)
        dev_t = t - device_offset_s
        out.append(ScheduledFrame(t, seq0 + i, dev_t, payload=("img", seq0 + i)))
        if i in duplicate_seqs:
            out.append(ScheduledFrame(t + 0.3 / fps, seq0 + i, dev_t, payload=("img", seq0 + i)))
    return out
