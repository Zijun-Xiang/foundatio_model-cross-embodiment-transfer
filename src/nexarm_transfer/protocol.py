"""CommProtocol framing for NexArm with two SEPARATE channels (SUP-02, FR1-03, FR2-01).

Frame: [0xFF][0xFF][ID][LEN][CMD][ARGS...][CHECKSUM]
    LEN       = len(ARGS) + 2
    CHECKSUM  = (~sum(ID, LEN, CMD, ARGS...)) & 0xFF   ("full" checksum)

STRICT channel (operational): parse_frame_strict / parse_position_reply
  * accepts the full checksum only; no legacy parameter exists on this channel
  * returns Frame / DecodedPositions with integrity "full"

DIAGNOSTIC channel (never operational): DiagnosticSession.parse_frame / parse_position_reply
  * opened only with an evidence-verified LegacyChecksumPolicy (capture file exists, non-empty,
    sha256 matches, non-placeholder firmware id / role) AND an explicit device_role that must
    equal the policy role; the role check happens at session construction
  * accepts frames whose checksum matches the full OR the master-firmware short formula, but
    EVERY result is a DiagnosticFrame / DiagnosticPositions with integrity "diagnostic" and
    payload_verified False -- even when the full checksum happens to match (FR2-01: a checksum
    coincidence must never upgrade a diagnostic-context frame)
  * StateValidator.update_from_decoded() maps DiagnosticPositions to integrity "diagnostic", which
    is never valid / training_ok / motion_ok and never seeds the guard

Whether the delivered firmware emits the short checksum at all is UNVERIFIED (needs an on-site
capture); the policy's file/hash check only proves the configured capture file is unmodified.
"""
from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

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

INTEGRITY_FULL = "full"
INTEGRITY_DIAGNOSTIC = "diagnostic"
DEVICE_ROLES = ("leader", "follower")

_PLACEHOLDERS = {"", "test", "tests", "testing", "unknown", "tbd", "todo", "n/a", "na", "none", "null", "?", "x", "xxx", "placeholder", "dummy", "fixme", "example"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_of_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


# ----------------------------------------------------------------------------- shared framing helpers
def full_checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def build_frame(device_id: int, cmd: int, args: bytes = b"") -> bytes:
    """Identical framing to the vendor driver (kept here so tests do not import pyserial)."""
    if not 0 <= len(args) <= 253:
        raise ValueError("payload too long for one-byte length field")
    body = bytes([device_id & 0xFF, (len(args) + 2) & 0xFF, cmd & 0xFF]) + args
    return HEADER + body + bytes([full_checksum(body)])


def _split(data: bytes, allow_trailing: bool) -> tuple[tuple[int, int, bytes, int, bytes, bytes] | None, FrameError | None]:
    """Common structural parse. Returns ((device_id, cmd, payload, checksum, body, header3), None) or (None, error)."""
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
    return (data[2], data[4], data[5 : total - 1], data[total - 1], body, data[2:5]), None


def _check_cmd_len(cmd: int, payload: bytes, expected_cmd, expected_payload_len) -> FrameError | None:
    if expected_cmd is not None and cmd != expected_cmd:
        return FrameError.UNEXPECTED_CMD
    if expected_payload_len is not None and len(payload) != expected_payload_len:
        return FrameError.UNEXPECTED_PAYLOAD_LEN
    return None


def _decode_raw(payload: bytes) -> tuple[tuple[int, ...], tuple[bool, ...]]:
    if len(payload) != POSITION_PAYLOAD_LEN:
        raise ValueError(f"position payload must be exactly {POSITION_PAYLOAD_LEN} bytes, got {len(payload)}")
    raw = tuple(struct.unpack_from("<h", payload, i * 2)[0] for i in range(JOINT_COUNT))
    return raw, tuple(POSITION_MIN <= v <= POSITION_MAX for v in raw)


# ----------------------------------------------------------------------------- STRICT channel
@dataclass(frozen=True)
class Frame:
    device_id: int
    cmd: int
    payload: bytes
    checksum_kind: str = INTEGRITY_FULL
    payload_verified: bool = True


@dataclass(frozen=True)
class DecodedPositions:
    """Operational reading: full checksum verified. Out-of-range values are reported, never clamped."""

    raw: tuple[int, ...]
    in_range: tuple[bool, ...]
    all_in_range: bool
    integrity: str = INTEGRITY_FULL
    payload_verified: bool = True

    @property
    def trusted(self) -> bool:
        return self.payload_verified and self.all_in_range


def parse_frame_strict(data: bytes, *, expected_cmd: int | None = None, expected_payload_len: int | None = None, allow_trailing: bool = False) -> tuple[Frame | None, FrameError | None]:
    """Operational parser: full checksum only. There is no legacy switch on this channel."""
    parts, err = _split(data, allow_trailing)
    if err is not None:
        return None, err
    device_id, cmd, payload, checksum, body, header3 = parts
    if checksum != full_checksum(body):
        if checksum == full_checksum(header3):
            return None, FrameError.LEGACY_SHORT_CHECKSUM_REJECTED
        return None, FrameError.BAD_CHECKSUM
    err = _check_cmd_len(cmd, payload, expected_cmd, expected_payload_len)
    if err is not None:
        return None, err
    return Frame(device_id=device_id, cmd=cmd, payload=payload), None


def decode_positions(payload: bytes) -> DecodedPositions:
    raw, in_range = _decode_raw(payload)
    return DecodedPositions(raw=raw, in_range=in_range, all_in_range=all(in_range))


def parse_position_reply(data: bytes, *, allow_trailing: bool = False) -> tuple[DecodedPositions | None, FrameError | None]:
    """Strict CMD 96 reply -> positions (integrity 'full'). Never clamps."""
    frame, err = parse_frame_strict(data, expected_cmd=CMD_READ_POS, expected_payload_len=POSITION_PAYLOAD_LEN, allow_trailing=allow_trailing)
    if err is not None:
        return None, err
    assert frame is not None
    return decode_positions(frame.payload), None


# ----------------------------------------------------------------------------- DIAGNOSTIC channel
@dataclass(frozen=True)
class LegacyChecksumPolicy:
    """Evidence-verified opt-in for the diagnostic channel. Construction fails unless the capture file exists,
    is non-empty and hashes to capture_sha256. The policy is an evidence RECORD, not a device identity proof."""

    firmware_id: str
    device_role: str            # "leader" | "follower"
    capture_evidence_path: str
    capture_sha256: str
    enabled: bool = False

    def __post_init__(self) -> None:
        for fld in ("firmware_id", "device_role", "capture_evidence_path", "capture_sha256"):
            v = getattr(self, fld)
            if not isinstance(v, str) or v.strip() == "" or v.strip().lower() in _PLACEHOLDERS:
                raise ValueError(f"LegacyChecksumPolicy.{fld} must be a non-placeholder string")
        if self.device_role not in DEVICE_ROLES:
            raise ValueError("device_role must be 'leader' or 'follower'")
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a bool")
        declared = self.capture_sha256.strip().lower()
        if not _SHA256_RE.match(declared):
            raise ValueError("capture_sha256 must be 64 hex characters")
        p = Path(self.capture_evidence_path)
        if not p.is_file():
            raise ValueError(f"capture evidence file not found: {p}")
        if p.stat().st_size == 0:
            raise ValueError(f"capture evidence file is empty: {p}")
        actual = sha256_of_file(p)
        if actual != declared:
            raise ValueError(f"capture evidence sha256 mismatch: declared {declared[:12]}..., actual {actual[:12]}...")
        object.__setattr__(self, "capture_sha256", declared)

    @property
    def verified_evidence(self) -> dict:
        return {"firmware_id": self.firmware_id, "device_role": self.device_role, "capture_evidence_path": self.capture_evidence_path, "capture_sha256": self.capture_sha256, "enabled": self.enabled,
                "proves": "the configured capture file exists and is unmodified; NOT that the delivered firmware emits short checksums, NOT payload integrity, NOT device identity"}


@dataclass(frozen=True)
class DiagnosticFrame:
    device_id: int
    cmd: int
    payload: bytes
    matched_formula: str            # "full" | "short" -- informational only
    checksum_kind: str = INTEGRITY_DIAGNOSTIC
    payload_verified: bool = False


@dataclass(frozen=True)
class DiagnosticPositions:
    """Diagnostic reading: NEVER operational. integrity is always 'diagnostic', payload_verified always False."""

    raw: tuple[int, ...]
    in_range: tuple[bool, ...]
    all_in_range: bool
    matched_formula: str
    integrity: str = INTEGRITY_DIAGNOSTIC
    payload_verified: bool = False

    @property
    def trusted(self) -> bool:
        return False


class DiagnosticSession:
    """Explicit diagnostic context. Role and evidence are checked here, once, at the entry point."""

    def __init__(self, policy: LegacyChecksumPolicy, device_role: str):
        if not isinstance(policy, LegacyChecksumPolicy):
            raise TypeError("policy must be a LegacyChecksumPolicy")
        if not policy.enabled:
            raise ValueError("policy is not enabled")
        if device_role not in DEVICE_ROLES:
            raise ValueError("device_role must be 'leader' or 'follower'")
        if device_role != policy.device_role:
            raise ValueError(f"device_role {device_role!r} does not match policy role {policy.device_role!r}")
        self.policy = policy
        self.device_role = device_role

    def parse_frame(self, data: bytes, *, expected_cmd: int | None = None, expected_payload_len: int | None = None, allow_trailing: bool = False) -> tuple[DiagnosticFrame | None, FrameError | None]:
        parts, err = _split(data, allow_trailing)
        if err is not None:
            return None, err
        device_id, cmd, payload, checksum, body, header3 = parts
        if checksum == full_checksum(body):
            formula = "full"
        elif checksum == full_checksum(header3):
            formula = "short"
        else:
            return None, FrameError.BAD_CHECKSUM
        err = _check_cmd_len(cmd, payload, expected_cmd, expected_payload_len)
        if err is not None:
            return None, err
        return DiagnosticFrame(device_id=device_id, cmd=cmd, payload=payload, matched_formula=formula), None

    def parse_position_reply(self, data: bytes, *, allow_trailing: bool = False) -> tuple[DiagnosticPositions | None, FrameError | None]:
        frame, err = self.parse_frame(data, expected_cmd=CMD_READ_POS, expected_payload_len=POSITION_PAYLOAD_LEN, allow_trailing=allow_trailing)
        if err is not None:
            return None, err
        assert frame is not None
        raw, in_range = _decode_raw(frame.payload)
        return DiagnosticPositions(raw=raw, in_range=in_range, all_in_range=all(in_range), matched_formula=frame.matched_formula), None
