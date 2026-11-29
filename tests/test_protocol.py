"""Offline frame-validation tests (SUP-02, FR1-03 + Codex supplementary check). No serial port is touched."""
import hashlib
import struct

import pytest

from nexarm_transfer import protocol as P


def positions_payload(vals):
    return b"".join(struct.pack("<h", v) for v in vals)


GOOD = [2048, 2048, 2048, 2048, 2048, 2000]


def short_checksum_frame(vals, corrupt=False):
    body = bytes([P.SYSTEM_ID, 14, P.CMD_READ_POS]) + positions_payload(vals)
    frame = bytearray(P.HEADER + body + bytes([P.full_checksum(body[:3])]))
    if corrupt:
        frame[6] ^= 0x10
    return bytes(frame)


@pytest.fixture
def capture(tmp_path):
    """A fake but REAL on-disk capture file with its true sha256 (stands in for an on-site capture)."""
    p = tmp_path / "serial_capture_leader_001.bin"
    p.write_bytes(short_checksum_frame(GOOD) * 20)
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def policy_from(capture, enabled=True, role="leader", **over):
    p, sha = capture
    kw = dict(firmware_id="NexArm-master-v1.2.3-captured-2026-11-30", device_role=role, capture_evidence_path=str(p), capture_sha256=sha, enabled=enabled)
    kw.update(over)
    return P.LegacyChecksumPolicy(**kw)


# ----------------------------------------------------------------------------- full checksum path
def test_good_reply_parses_with_full_checksum():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD))
    dec, err = P.parse_position_reply(frame)
    assert err is None
    assert dec.raw == tuple(GOOD)
    assert dec.all_in_range
    assert dec.integrity == "full" and dec.payload_verified and dec.trusted


def test_wrong_command_code_rejected():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_TORQUE, positions_payload(GOOD))
    dec, err = P.parse_position_reply(frame)
    assert dec is None and err == P.FrameError.UNEXPECTED_CMD


def test_extra_payload_bytes_rejected():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD) + b"\x00\x00")
    dec, err = P.parse_position_reply(frame)
    assert dec is None and err == P.FrameError.UNEXPECTED_PAYLOAD_LEN


def test_truncated_frame_rejected():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD))
    dec, err = P.parse_position_reply(frame[:-3])
    assert dec is None and err == P.FrameError.TRUNCATED


def test_trailing_bytes_rejected_unless_allowed():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)) + b"\x00"
    assert P.parse_position_reply(frame)[1] == P.FrameError.TRAILING_BYTES
    assert P.parse_position_reply(frame, allow_trailing=True)[1] is None


def test_corrupted_payload_byte_rejected_under_full_checksum():
    frame = bytearray(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)))
    frame[6] ^= 0x10
    dec, err = P.parse_position_reply(bytes(frame))
    assert dec is None and err == P.FrameError.BAD_CHECKSUM


def test_out_of_range_values_reported_not_clamped():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload([-1, 5000, 2048, 2048, 2048, 2048]))
    dec, err = P.parse_position_reply(frame)
    assert err is None
    assert dec.raw[:2] == (-1, 5000)
    assert dec.in_range[:2] == (False, False)
    assert not dec.all_in_range and not dec.trusted


def test_bad_header_and_too_short():
    assert P.parse_frame_strict(b"\x00\xff\xff\x02\x60\x00")[1] == P.FrameError.BAD_HEADER
    assert P.parse_frame_strict(b"\xff\xff\x01")[1] == P.FrameError.TOO_SHORT


def test_decode_requires_exact_length():
    with pytest.raises(ValueError):
        P.decode_positions(b"\x00" * 11)


# ----------------------------------------------------------------------------- legacy short checksum policy
def test_legacy_short_checksum_rejected_by_default():
    dec, err = P.parse_position_reply(short_checksum_frame(GOOD))
    assert dec is None and err == P.FrameError.LEGACY_SHORT_CHECKSUM_REJECTED
    dec, err = P.parse_position_reply(short_checksum_frame(GOOD), device_role="leader")
    assert dec is None and err == P.FrameError.LEGACY_SHORT_CHECKSUM_REJECTED


def test_no_string_or_bool_switch_exists():
    with pytest.raises(TypeError):
        P.parse_position_reply(short_checksum_frame(GOOD), allow_legacy_short_checksum=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        P.parse_position_reply(short_checksum_frame(GOOD), legacy_reason="firmware X")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        P.parse_position_reply(short_checksum_frame(GOOD), legacy=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        P.parse_position_reply(short_checksum_frame(GOOD), legacy="firmware X")  # type: ignore[arg-type]


def test_policy_rejects_nonexistent_capture_file(tmp_path):
    """Codex supplementary check: does-not-exist.pcap + a*64 must NOT construct a policy."""
    with pytest.raises(ValueError, match="not found"):
        P.LegacyChecksumPolicy(firmware_id="fw-1.2.3", device_role="leader", capture_evidence_path=str(tmp_path / "does-not-exist.pcap"), capture_sha256="a" * 64, enabled=True)


def test_policy_rejects_hash_mismatch_and_empty_file(tmp_path, capture):
    p, sha = capture
    with pytest.raises(ValueError, match="mismatch"):
        P.LegacyChecksumPolicy(firmware_id="fw-1.2.3", device_role="leader", capture_evidence_path=str(p), capture_sha256="a" * 64, enabled=True)
    p.write_bytes(p.read_bytes() + b"\x00")  # tamper after hashing
    with pytest.raises(ValueError, match="mismatch"):
        P.LegacyChecksumPolicy(firmware_id="fw-1.2.3", device_role="leader", capture_evidence_path=str(p), capture_sha256=sha, enabled=True)
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        P.LegacyChecksumPolicy(firmware_id="fw-1.2.3", device_role="leader", capture_evidence_path=str(empty), capture_sha256=hashlib.sha256(b"").hexdigest(), enabled=True)


@pytest.mark.parametrize(
    "over",
    [
        {"firmware_id": " "},
        {"firmware_id": "test"},
        {"firmware_id": "unknown"},
        {"firmware_id": "TBD"},
        {"firmware_id": "example"},
        {"device_role": "robot"},
        {"device_role": ""},
        {"capture_evidence_path": ""},
        {"capture_evidence_path": "n/a"},
        {"capture_sha256": "abc"},
        {"capture_sha256": "z" * 64},
        {"capture_sha256": " "},
        {"enabled": "yes"},
    ],
)
def test_policy_rejects_blank_placeholder_or_malformed_fields(capture, over):
    with pytest.raises(ValueError):
        policy_from(capture, **over)


def test_valid_policy_constructs_and_reports_what_it_proves(capture):
    pol = policy_from(capture)
    ev = pol.verified_evidence
    assert ev["capture_sha256"] == capture[1]
    assert "NOT payload integrity" in ev["proves"]


def test_disabled_policy_still_rejects(capture):
    dec, err = P.parse_position_reply(short_checksum_frame(GOOD), legacy=policy_from(capture, enabled=False), device_role="leader")
    assert dec is None and err == P.FrameError.LEGACY_SHORT_CHECKSUM_REJECTED


def test_enabled_policy_requires_matching_bus_role(capture):
    pol = policy_from(capture, role="leader")
    assert P.parse_position_reply(short_checksum_frame(GOOD), legacy=pol)[1] == P.FrameError.LEGACY_ROLE_MISMATCH               # role not stated
    assert P.parse_position_reply(short_checksum_frame(GOOD), legacy=pol, device_role="follower")[1] == P.FrameError.LEGACY_ROLE_MISMATCH
    with pytest.raises(ValueError):
        P.parse_position_reply(short_checksum_frame(GOOD), legacy=pol, device_role="robot")


def test_enabled_policy_accepts_but_marks_integrity_degraded(capture):
    dec, err = P.parse_position_reply(short_checksum_frame(GOOD), legacy=policy_from(capture), device_role="leader")
    assert err is None
    assert dec.integrity == "legacy_short"
    assert dec.payload_verified is False
    assert dec.all_in_range and not dec.trusted  # in range but NOT trusted


def test_enabled_policy_cannot_detect_payload_corruption(capture):
    """Documents WHY the legacy mode is diagnostic only: payload corruption is invisible to the short checksum."""
    dec, err = P.parse_position_reply(short_checksum_frame(GOOD, corrupt=True), legacy=policy_from(capture), device_role="leader")
    assert err is None and dec.raw[0] != GOOD[0]
    assert dec.integrity == "legacy_short" and not dec.payload_verified


def test_legacy_reading_never_becomes_valid_state(capture):
    """End-to-end: a legacy_short reading passed through StateValidator is never training/motion grade."""
    from nexarm_transfer.contracts import JOINT_NAMES
    from nexarm_transfer.state_validity import StateValidator

    dec, _ = P.parse_position_reply(short_checksum_frame(GOOD), legacy=policy_from(capture), device_role="leader")
    v = StateValidator(JOINT_NAMES)
    s = v.update(list(dec.raw), now=1.0, integrity=dec.integrity)
    assert not s.all_valid and not s.training_ok and not s.motion_ok and not s.usable


def test_full_checksum_frame_stays_full_even_with_policy(capture):
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD))
    dec, err = P.parse_position_reply(frame, legacy=policy_from(capture), device_role="leader")
    assert err is None and dec.integrity == "full" and dec.payload_verified


def test_frame_carries_checksum_kind(capture):
    f, _ = P.parse_frame_strict(short_checksum_frame(GOOD), legacy=policy_from(capture), device_role="leader")
    assert f.checksum_kind == "legacy_short" and f.payload_verified is False
    g, _ = P.parse_frame_strict(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)))
    assert g.checksum_kind == "full" and g.payload_verified is True
