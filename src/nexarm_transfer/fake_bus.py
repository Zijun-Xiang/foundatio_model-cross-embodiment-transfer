"""FakeFrameBus / FakeClock: scripted transport for offline tests and the fault-injection log (round 6).

Never touches a serial port. Shared by tests/ and scripts/m2_fault_injection_log.py so the logged
call chains are the very ones the tests exercise.

  replies   device answers, one per request_positions(): bytes, None (= timeout) or a callable(bus)
            that may advance the clock before returning bytes/None (late reply)
  pending   bytes already sitting in the input buffer BEFORE any request of this session (residual
            frames after a reconnect); returned first by request_positions(); cleared by flush()
  fail      {method: exc} or {method: (exc, "before" | "after")}: raise once, before the method
            acts or after it acted (partial effect, e.g. the write reached the wire but the ack raised)
  hooks     {(method, "before" | "after"): callable}: run ONCE inside the transport call (lifecycle calls made
            while an I/O call is outstanding, FR6-01); the callable may call the wrapper's public methods
  torque    the PHYSICAL torque state as the fake device sees it (None = never set)
  attribution_guarantee  set to "isolated_request_response" to model an adapter that isolates request/response
            itself (used with GuardedFollower(transport_contract="isolated_request_response"))
  strict    True = refuse I/O on a closed port and torque/position/request I/O without the bridge (like a real
            serial adapter; mirrors the reviewer's round-8 bus): enter/exit_bridge and flush need the port open,
            set_torque / request_positions / write_positions need open AND bridge; close() is idempotent
"""
from __future__ import annotations

import struct
from collections.abc import Callable, Sequence
from typing import Any

from . import protocol as P


class FakeClock:
    def __init__(self, t: float = 100.0):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


def payload(vals: Sequence[int]) -> bytes:
    return b"".join(struct.pack("<h", int(v)) for v in vals)


def good_frame(vals: Sequence[int] = (2048, 2048, 2048, 2048, 2048, 2000)) -> bytes:
    """CMD 96 reply with the FULL checksum (strict channel accepts it)."""
    return P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, payload(list(vals)))


def short_frame(vals: Sequence[int] = (2048, 2048, 2048, 2048, 2048, 2000)) -> bytes:
    """CMD 96 reply with the vendor's SHORT (header-only) checksum: rejected by the strict channel."""
    body = bytes([P.SYSTEM_ID, 14, P.CMD_READ_POS]) + payload(list(vals))
    return P.HEADER + body + bytes([P.full_checksum(body[:3])])


def wrong_cmd_frame(vals: Sequence[int] = (2048,) * 6) -> bytes:
    return P.build_frame(P.SYSTEM_ID, P.CMD_TORQUE, payload(list(vals)))


def delayed(frame: bytes | None, seconds: float, clock: FakeClock) -> Callable[[Any], bytes | None]:
    """A reply that arrives `seconds` after the request (advances the fake clock inside the bus call)."""

    def _reply(_bus: Any) -> bytes | None:
        clock.advance(seconds)
        return frame

    return _reply


class FakeFrameBus:
    def __init__(self, replies: Sequence[Any] = (), pending: Sequence[bytes] = (), fail: dict | None = None, has_flush: bool = True,
                 hooks: dict | None = None, attribution_guarantee: str | None = None, strict: bool = False):
        self.strict = strict
        self.replies = list(replies)
        self.pending = list(pending)
        self.fail = dict(fail or {})
        self.hooks = dict(hooks or {})
        if attribution_guarantee is not None:
            self.attribution_guarantee = attribution_guarantee
        self.calls: list[tuple] = []
        self.written: list[list[int]] = []
        self.torque: bool | None = None
        self.bridge = False
        self._open = False
        self.flushes = 0
        if not has_flush:
            self.flush = None  # type: ignore[assignment]  # the wrapper checks callable(bus.flush)

    # ------------------------------------------------------------------ fault injection
    def _maybe_fail(self, name: str, when: str) -> None:
        hook = self.hooks.pop((name, when), None)
        if hook is not None:
            self.calls.append((f"{name}:hook_{when}",))
            hook()
        spec = self.fail.get(name)
        if spec is None:
            return
        exc, w = spec if isinstance(spec, tuple) else (spec, "before")
        if w != when:
            return
        self.fail.pop(name)  # one-shot
        self.calls.append((f"{name}:raise_{when}", type(exc).__name__))
        raise exc

    def _require(self, name: str, bridge: bool = False) -> None:
        if self.strict and (not self._open or (bridge and not self.bridge)):
            self.calls.append((f"{name}:refused_closed_or_no_bridge", self._open, self.bridge))
            raise OSError(f"transport closed or bridge off: {name}")

    # ------------------------------------------------------------------ transport
    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        self._maybe_fail("open", "before")
        self._open = True
        self.calls.append(("open",))
        self._maybe_fail("open", "after")

    def close(self) -> None:
        self._maybe_fail("close", "before")
        self._open = False
        self.calls.append(("close",))
        self._maybe_fail("close", "after")

    def enter_bridge(self) -> None:
        self._require("enter_bridge")
        self._maybe_fail("enter_bridge", "before")
        self.bridge = True
        self.calls.append(("enter_bridge",))
        self._maybe_fail("enter_bridge", "after")

    def exit_bridge(self) -> None:
        self._require("exit_bridge")
        self._maybe_fail("exit_bridge", "before")
        self.bridge = False
        self.calls.append(("exit_bridge",))
        self._maybe_fail("exit_bridge", "after")

    def flush(self) -> None:
        self._require("flush")
        self._maybe_fail("flush", "before")
        self.flushes += 1
        self.calls.append(("flush", len(self.pending)))
        self.pending.clear()
        self._maybe_fail("flush", "after")

    def request_positions(self) -> bytes | None:
        self._require("request_positions", bridge=True)
        self._maybe_fail("request_positions", "before")
        self.calls.append(("request_positions",))
        if self.pending:                       # residual bytes are returned before any real answer
            r: Any = self.pending.pop(0)
        elif self.replies:
            r = self.replies.pop(0)
        else:
            r = None
        if callable(r):
            r = r(self)
        self._maybe_fail("request_positions", "after")
        return r

    def write_positions(self, positions: Sequence[int]) -> None:
        self._require("write_positions", bridge=True)
        self._maybe_fail("write_positions", "before")
        self.written.append(list(positions))
        self.calls.append(("write_positions", list(positions)))
        self._maybe_fail("write_positions", "after")

    def set_torque(self, on: bool) -> None:
        self._require("set_torque", bridge=True)
        self._maybe_fail("set_torque", "before")
        self.torque = bool(on)
        self.calls.append(("set_torque", bool(on)))
        self._maybe_fail("set_torque", "after")
