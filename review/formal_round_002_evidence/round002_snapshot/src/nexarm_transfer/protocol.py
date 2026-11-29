"""Strict CommProtocol framing for NexArm (SUP-02; round 2 binds the legacy path to evidence, FR1-03).

Frame: [0xFF][0xFF][ID][LEN][CMD][ARGS...][CHECKSUM]
    LEN       = len(ARGS) + 2
    CHECKSUM  = (~sum(ID, LEN, CMD, ARGS...)) & 0xFF   ("full" checksum)

The vendored driver (vendor/lerobot-nexarm/src/lerobot/motors/nexarm/nexarm.py) has two
validation gaps that the independent review reproduced (SUP-02):
  1. parse_frame unconditionally accepts a "short" checksum computed over ID, LEN, CMD only,
     so a corrupted payload with an unchanged header still passes.
  2. read_positions never checks the reply command code and accepts any payload >= 12 bytes.

Legacy short checksum: DIAGNOSTIC path only (round 2, Codex supplementary check)
  * OFF by default. There is no boolean/string switch.
  * It can only be unlocked through a LegacyChecksumPolicy whose construction VERIFIES the
    evidence: the capture file must exist and be non-empty, its sha256 must equal
    capture_sha256, firmware id / role must be non-placeholder, enabled must be True.
    Format checks alone never unlock it.
  * The parser additionally requires the caller to state the bus role (device_role) and
    rejects the short checksum when it differs from the policy's role.
  * Even then a frame accepted through the short checksum carries checksum_kind="legacy_short"
    and payload_verified=False; DecodedPositions.integrity propagates that, and
    StateValidator never marks such readings valid (training_ok / motion_ok stay False).
    A short checksum does not cover the payload, so it can never prove payload integrity.
  * A verified capture file proves only that the configured capture exists and is unmodified.
    Whether the delivered firmware emits the short checksum at all is UNVERIFIED until an
    on-site capture is taken with the user present.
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
INTEGRITY_LEGACY = "legacy_short"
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
    LEGACY_ROLE_MISMATCH = "legacy_role_mismatch"
    UNEXPECTED_CMD = "unexpected_cmd"
    UNEXPECTED_PAYLOAD_LEN = "unexpected_payload_len"


@dataclass(frozen=True)
class LegacyChecksumPolicy:
    """Evidence-verified, diagnostic-only opt-in for the master-firmware short checksum.

    Construction fails unless the capture file exists, is non-empty and hashes to capture_sha256.
    Data parsed under this policy is marked integrity="legacy_short" and is never training/motion grade.
    """

    firmware_id: str
    device_role: str            # "leader" | "follower"  (must match the bus the parser serves)
    capture_evidence_path: str  # on-disk capture of real replies that showed the short checksum
    capture_sha256: str         # sha256 of that capture file, verified at construction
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
                "proves": "the configured capture file exists and is unmodified; NOT that the delivered firmware emits short checksums, NOT payload integrity"}


@dataclass(frozen=True)
class Frame:
    device_id: int
    cmd: int
    payload: bytes
    checksum_kind: str          # "full" or "legacy_short"
    payload_verified: bool      # True only when the checksum covered the payload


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
    legacy: LegacyChecksumPolicy | None = None,
    device_role: str | None = None,
    allow_trailing: bool = False,
) -> tuple[Frame | None, FrameError | None]:
    """Parse exactly one frame. Returns (frame, None) or (None, error).

    A short checksum is accepted only when `legacy` is an evidence-verified LegacyChecksumPolicy
    with enabled=True AND `device_role` equals the policy's role; the resulting Frame then carries
    checksum_kind="legacy_short" and payload_verified=False.
    """
    if legacy is not None and not isinstance(legacy, LegacyChecksumPolicy):
        raise TypeError("legacy must be a LegacyChecksumPolicy or None")
    if device_role is not None and device_role not in DEVICE_ROLES:
        raise ValueError("device_role must be 'leader', 'follower' or None")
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
    if checksum == full_checksum(body):
        kind, verified = INTEGRITY_FULL, True
    elif checksum == full_checksum(data[2:5]):
        if legacy is None or not legacy.enabled:
            return None, FrameError.LEGACY_SHORT_CHECKSUM_REJECTED
        if device_role is None or device_role != legacy.device_role:
            return None, FrameError.LEGACY_ROLE_MISMATCH
        kind, verified = INTEGRITY_LEGACY, False
    else:
        return None, FrameError.BAD_CHECKSUM
    cmd = data[4]
    payload = data[5 : total - 1]
    if expected_cmd is not None and cmd != expected_cmd:
        return None, FrameError.UNEXPECTED_CMD
    if expected_payload_len is not None and len(payload) != expected_payload_len:
        return None, FrameError.UNEXPECTED_PAYLOAD_LEN
    return Frame(device_id=data[2], cmd=cmd, payload=payload, checksum_kind=kind, payload_verified=verified), None


@dataclass(frozen=True)
class DecodedPositions:
    raw: tuple[int, ...]          # as transmitted (int16), NOT clamped
    in_range: tuple[bool, ...]    # 0..4095 check per joint
    all_in_range: bool
    integrity: str = INTEGRITY_FULL   # "full" | "legacy_short"
    payload_verified: bool = True

    @property
    def trusted(self) -> bool:
        """Payload integrity proven AND all joints in range."""
        return self.payload_verified and self.all_in_range


def decode_positions(payload: bytes, integrity: str = INTEGRITY_FULL) -> DecodedPositions:
    """Decode a CMD 96 reply payload. Out-of-range values are reported, never silently clamped.

    The vendor driver clamps int16 values into 0..4095, which turns a corrupted -1 or 30000
    into a plausible-looking 0 or 4095. Here the caller sees the truth and decides.
    """
    if len(payload) != POSITION_PAYLOAD_LEN:
        raise ValueError(f"position payload must be exactly {POSITION_PAYLOAD_LEN} bytes, got {len(payload)}")
    if integrity not in (INTEGRITY_FULL, INTEGRITY_LEGACY):
        raise ValueError("integrity must be 'full' or 'legacy_short'")
    raw = tuple(struct.unpack_from("<h", payload, i * 2)[0] for i in range(JOINT_COUNT))
    in_range = tuple(POSITION_MIN <= v <= POSITION_MAX for v in raw)
    return DecodedPositions(raw=raw, in_range=in_range, all_in_range=all(in_range), integrity=integrity, payload_verified=integrity == INTEGRITY_FULL)


def parse_position_reply(
    data: bytes,
    *,
    legacy: LegacyChecksumPolicy | None = None,
    device_role: str | None = None,
    allow_trailing: bool = False,
) -> tuple[DecodedPositions | None, FrameError | None]:
    """Strict CMD 96 reply -> positions. Never clamps; carries the checksum kind as `integrity`."""
    frame, err = parse_frame_strict(
        data, expected_cmd=CMD_READ_POS, expected_payload_len=POSITION_PAYLOAD_LEN, legacy=legacy, device_role=device_role, allow_trailing=allow_trailing
    )
    if err is not None:
        return None, err
    assert frame is not None
    return decode_positions(frame.payload, integrity=frame.checksum_kind), None
