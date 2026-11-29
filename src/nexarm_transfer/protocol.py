"""Strict CommProtocol framing for NexArm (addresses SUP-02).

Frame: [0xFF][0xFF][ID][LEN][CMD][ARGS...][CHECKSUM]
    LEN       = len(ARGS) + 2
    CHECKSUM  = (~sum(ID, LEN, CMD, ARGS...)) & 0xFF   ("full" checksum)

The vendored driver (vendor/lerobot-nexarm/src/lerobot/motors/nexarm/nexarm.py) has two
validation gaps that the independent review reproduced (SUP-02):
  1. parse_frame unconditionally accepts a "short" checksum computed over ID, LEN, CMD only,
     so a corrupted payload with an unchanged header still passes.
  2. read_positions never checks the reply command code and accepts any payload >= 12 bytes.

This module provides a strict parser. The legacy short checksum is OFF by default and can only
be enabled explicitly with a reason string, because whether the delivered firmware emits it is
UNVERIFIED (needs on-site capture of real replies).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import Enum

HEADER = b"\xff\xff"
SYSTEM_ID = 0xFF

CMD_LEROBOT_MODE = 68
CMD_READ_POS = 96
CMD_WRITE_POS = 97
CMD_TORQUE = 98
CMD_SET_MOTION_PARAMS = 56

JOINT_COUNT = 6
POSITION_PAYLOAD_LEN = JOINT_COUNT * 2  # 6 x int16 little-endian
POSITION_MIN = 0
POSITION_MAX = 4095


class FrameError(str, Enum):
    TOO_SHORT = "too_short"
    BAD_HEADER = "bad_header"
    LENGTH_FIELD_INVALID = "length_field_invalid"
    TRUNCATED = "truncated"
    TRAILING_BYTES = "trailing_bytes"
    BAD_CHECKSUM = "bad_checksum"
    LEGACY_SHORT_CHECKSUM_REJECTED = "legacy_short_checksum_rejected"
    UNEXPECTED_CMD = "unexpected_cmd"
    UNEXPECTED_PAYLOAD_LEN = "unexpected_payload_len"


@dataclass(frozen=True)
class Frame:
    device_id: int
    cmd: int
    payload: bytes
    checksum_kind: str  # "full" or "legacy_short"


def full_checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def build_frame(device_id: int, cmd: int, args: bytes = b"") -> bytes:
    """Identical framing to the vendor driver (kept here so tests do not import pyserial)."""
    if not 0 <= len(args) <= 253:
        raise ValueError("payload too long for one-byte length field")
    body = bytes([device_id & 0xFF, (len(args) + 2) & 0xFF, cmd & 0xFF]) + args
    return HEADER + body + bytes([full_checksum(body)])


def parse_frame_strict(
    data: bytes,
    *,
    expected_cmd: int | None = None,
    expected_payload_len: int | None = None,
    allow_legacy_short_checksum: bool = False,
    legacy_reason: str | None = None,
    allow_trailing: bool = False,
) -> tuple[Frame | None, FrameError | None]:
    """Parse exactly one frame. Returns (frame, None) or (None, error).

    allow_legacy_short_checksum must come with a legacy_reason (e.g. a firmware version string
    captured on site). Without a reason the flag is ignored and short checksums are rejected.
    """
    data = bytes(data)
    if len(data) < 6:
        return None, FrameError.TOO_SHORT
    if data[:2] != HEADER:
        return None, FrameError.BAD_HEADER
    length = data[3]
    if length < 2:
        return None, FrameError.LENGTH_FIELD_INVALID
    total = 4 + length
    if len(data) < total:
        return None, FrameError.TRUNCATED
    if len(data) > total and not allow_trailing:
        return None, FrameError.TRAILING_BYTES
    body = data[2 : total - 1]
    checksum = data[total - 1]
    kind = None
    if checksum == full_checksum(body):
        kind = "full"
    elif checksum == full_checksum(data[2:5]):
        if allow_legacy_short_checksum and legacy_reason:
            kind = "legacy_short"
        else:
            return None, FrameError.LEGACY_SHORT_CHECKSUM_REJECTED
    else:
        return None, FrameError.BAD_CHECKSUM
    cmd = data[4]
    payload = data[5 : total - 1]
    if expected_cmd is not None and cmd != expected_cmd:
        return None, FrameError.UNEXPECTED_CMD
    if expected_payload_len is not None and len(payload) != expected_payload_len:
        return None, FrameError.UNEXPECTED_PAYLOAD_LEN
    return Frame(device_id=data[2], cmd=cmd, payload=payload, checksum_kind=kind), None


@dataclass(frozen=True)
class DecodedPositions:
    raw: tuple[int, ...]          # as transmitted (int16), NOT clamped
    in_range: tuple[bool, ...]    # 0..4095 check per joint
    all_in_range: bool


def decode_positions(payload: bytes) -> DecodedPositions:
    """Decode a CMD 96 reply payload. Out-of-range values are reported, never silently clamped.

    The vendor driver clamps int16 values into 0..4095, which turns a corrupted -1 or 30000
    into a plausible-looking 0 or 4095. Here the caller sees the truth and decides.
    """
    if len(payload) != POSITION_PAYLOAD_LEN:
        raise ValueError(f"position payload must be exactly {POSITION_PAYLOAD_LEN} bytes, got {len(payload)}")
    raw = tuple(struct.unpack_from("<h", payload, i * 2)[0] for i in range(JOINT_COUNT))
    in_range = tuple(POSITION_MIN <= v <= POSITION_MAX for v in raw)
    return DecodedPositions(raw=raw, in_range=in_range, all_in_range=all(in_range))


def parse_position_reply(data: bytes, **kwargs) -> tuple[DecodedPositions | None, FrameError | str | None]:
    """Convenience: strict CMD 96 reply -> positions. Never clamps."""
    frame, err = parse_frame_strict(data, expected_cmd=CMD_READ_POS, expected_payload_len=POSITION_PAYLOAD_LEN, **kwargs)
    if err is not None:
        return None, err
    assert frame is not None
    return decode_positions(frame.payload), None
