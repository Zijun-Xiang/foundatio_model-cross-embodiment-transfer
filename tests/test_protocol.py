"""Offline frame-validation tests: strict channel vs diagnostic channel (SUP-02, FR1-03, FR2-01). No serial port."""
import hashlib
import struct

import pytest

from nexarm_transfer import protocol as P
from nexarm_transfer.command_guard import CommandGuard, JointLimits
from nexarm_transfer.contracts import JOINT_NAMES
from nexarm_transfer.state_validity import StateValidator


def positions_payload(vals):
    return b"".join(struct.pack("<h", v) for v in vals)


GOOD = [2048, 2048, 2048, 2048, 2048, 2000]


def short_checksum_frame(vals, corrupt=False):
    body = bytes([P.SYSTEM_ID, 14, P.CMD_READ_POS]) + positions_payload(vals)
    frame = bytearray(P.HEADER + body + bytes([P.full_checksum(body[:3])]))
    if corrupt:
        frame[6] ^= 0x10
    return bytes(frame)


def coincidence_vals():
    """Payload whose bytes sum to 0 mod 256 so the FULL and SHORT checksum formulas give the same byte."""
    vals = [2048, 2048, 2048, 2048, 2048, 2048]
    for last in range(0, 4096):
        cand = vals[:5] + [last]
        if sum(positions_payload(cand)) % 256 == 0:
            return cand
    raise AssertionError("no coincidence payload found")


@pytest.fixture
def capture(tmp_path):
    p = tmp_path / "serial_capture_leader_001.bin"
    p.write_bytes(short_checksum_frame(GOOD) * 20)
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def policy_from(capture, enabled=True, role="leader", **over):
    p, sha = capture
    kw = dict(firmware_id="NexArm-master-v1.2.3-captured-2026-11-30", device_role=role, capture_evidence_path=str(p), capture_sha256=sha, enabled=enabled)
    kw.update(over)
    return P.LegacyChecksumPolicy(**kw)


# ----------------------------------------------------------------------------- strict channel
def test_good_reply_parses_with_full_checksum():
    dec, err = P.parse_position_reply(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)))
    assert err is None and dec.raw == tuple(GOOD) and dec.all_in_range
    assert dec.integrity == "full" and dec.payload_verified and dec.trusted
    assert type(dec).__name__ == "DecodedPositions"


def test_wrong_command_code_rejected():
    dec, err = P.parse_position_reply(P.build_frame(P.SYSTEM_ID, P.CMD_TORQUE, positions_payload(GOOD)))
    assert dec is None and err == P.FrameError.UNEXPECTED_CMD


def test_extra_payload_bytes_rejected():
    dec, err = P.parse_position_reply(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD) + b"\x00\x00"))
    assert dec is None and err == P.FrameError.UNEXPECTED_PAYLOAD_LEN


def test_truncated_frame_rejected():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD))
    assert P.parse_position_reply(frame[:-3]) == (None, P.FrameError.TRUNCATED)


def test_trailing_bytes_rejected_unless_allowed():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)) + b"\x00"
    assert P.parse_position_reply(frame)[1] == P.FrameError.TRAILING_BYTES
    assert P.parse_position_reply(frame, allow_trailing=True)[1] is None


def test_corrupted_payload_byte_rejected_under_full_checksum():
    frame = bytearray(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)))
    frame[6] ^= 0x10
    assert P.parse_position_reply(bytes(frame)) == (None, P.FrameError.BAD_CHECKSUM)


def test_out_of_range_values_reported_not_clamped():
    dec, err = P.parse_position_reply(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload([-1, 5000, 2048, 2048, 2048, 2048])))
    assert err is None and dec.raw[:2] == (-1, 5000) and dec.in_range[:2] == (False, False) and not dec.trusted


def test_bad_header_and_too_short():
    assert P.parse_frame_strict(b"\x00\xff\xff\x02\x60\x00")[1] == P.FrameError.BAD_HEADER
    assert P.parse_frame_strict(b"\xff\xff\x01")[1] == P.FrameError.TOO_SHORT


def test_decode_requires_exact_length():
    with pytest.raises(ValueError):
        P.decode_positions(b"\x00" * 11)


def test_strict_channel_rejects_short_checksum_and_has_no_legacy_parameter(capture):
    assert P.parse_position_reply(short_checksum_frame(GOOD)) == (None, P.FrameError.LEGACY_SHORT_CHECKSUM_REJECTED)
    with pytest.raises(TypeError):
        P.parse_position_reply(short_checksum_frame(GOOD), legacy=policy_from(capture))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        P.parse_position_reply(short_checksum_frame(GOOD), allow_legacy_short_checksum=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        P.parse_frame_strict(short_checksum_frame(GOOD), device_role="leader")  # type: ignore[call-arg]


def test_strict_channel_accepts_coincidence_frame_as_full():
    """A frame whose full checksum is valid is valid in strict mode even if it also equals the short formula
    (FR2-01 acceptance: do not treat every coincidence as bad in the confirmed-full protocol mode)."""
    vals = coincidence_vals()
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(vals))
    assert frame[-1] == P.full_checksum(frame[2:5])  # the two formulas coincide
    dec, err = P.parse_position_reply(frame)
    assert err is None and dec.integrity == "full" and dec.trusted


# ----------------------------------------------------------------------------- policy evidence (FR1-03 + supplementary)
def test_policy_rejects_nonexistent_capture_file(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        P.LegacyChecksumPolicy(firmware_id="fw-1.2.3", device_role="leader", capture_evidence_path=str(tmp_path / "does-not-exist.pcap"), capture_sha256="a" * 64, enabled=True)


def test_policy_rejects_hash_mismatch_and_empty_file(tmp_path, capture):
    p, sha = capture
    with pytest.raises(ValueError, match="mismatch"):
        P.LegacyChecksumPolicy(firmware_id="fw-1.2.3", device_role="leader", capture_evidence_path=str(p), capture_sha256="a" * 64, enabled=True)
    p.write_bytes(p.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="mismatch"):
        P.LegacyChecksumPolicy(firmware_id="fw-1.2.3", device_role="leader", capture_evidence_path=str(p), capture_sha256=sha, enabled=True)
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        P.LegacyChecksumPolicy(firmware_id="fw-1.2.3", device_role="leader", capture_evidence_path=str(empty), capture_sha256=hashlib.sha256(b"").hexdigest(), enabled=True)


@pytest.mark.parametrize("over", [
    {"firmware_id": " "}, {"firmware_id": "test"}, {"firmware_id": "unknown"}, {"firmware_id": "TBD"}, {"firmware_id": "example"},
    {"device_role": "robot"}, {"device_role": ""}, {"capture_evidence_path": ""}, {"capture_evidence_path": "n/a"},
    {"capture_sha256": "abc"}, {"capture_sha256": "z" * 64}, {"capture_sha256": " "}, {"enabled": "yes"},
])
def test_policy_rejects_blank_placeholder_or_malformed_fields(capture, over):
    with pytest.raises(ValueError):
        policy_from(capture, **over)


def test_valid_policy_reports_what_it_proves(capture):
    ev = policy_from(capture).verified_evidence
    assert ev["capture_sha256"] == capture[1] and "NOT device identity" in ev["proves"]


# ----------------------------------------------------------------------------- diagnostic channel (FR2-01)
def test_diagnostic_session_requires_enabled_policy_and_matching_role(capture):
    with pytest.raises(ValueError, match="not enabled"):
        P.DiagnosticSession(policy_from(capture, enabled=False), "leader")
    with pytest.raises(ValueError, match="does not match"):
        P.DiagnosticSession(policy_from(capture, role="leader"), "follower")
    with pytest.raises(ValueError):
        P.DiagnosticSession(policy_from(capture), "robot")
    with pytest.raises(TypeError):
        P.DiagnosticSession("policy", "leader")  # type: ignore[arg-type]
    assert P.DiagnosticSession(policy_from(capture), "leader").device_role == "leader"


def test_diagnostic_results_are_never_trusted_even_when_full_checksum_matches(capture):
    s = P.DiagnosticSession(policy_from(capture), "leader")
    full = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD))
    dec, err = s.parse_position_reply(full)
    assert err is None and type(dec).__name__ == "DiagnosticPositions"
    assert dec.integrity == "diagnostic" and dec.payload_verified is False and dec.trusted is False and dec.matched_formula == "full"
    short, err = s.parse_position_reply(short_checksum_frame(GOOD))
    assert err is None and short.matched_formula == "short" and short.integrity == "diagnostic" and not short.trusted
    coinc, err = s.parse_position_reply(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(coincidence_vals())))
    assert err is None and coinc.integrity == "diagnostic" and not coinc.trusted
    corrupt, err = s.parse_position_reply(short_checksum_frame(GOOD, corrupt=True))
    assert err is None and corrupt.raw[0] != GOOD[0] and not corrupt.trusted   # corruption invisible to the short formula -> never operational
    assert s.parse_position_reply(bytes(bytearray(full[:-1]) + bytes([full[-1] ^ 0x55])))[1] == P.FrameError.BAD_CHECKSUM


def test_diagnostic_chain_parser_state_seed_guard_never_arms(capture):
    """parser -> StateValidator -> CommandGuard: diagnostic readings never become valid, never seed, never move."""
    s = P.DiagnosticSession(policy_from(capture), "leader")
    v = StateValidator(JOINT_NAMES, max_stale_s=10.0)
    g = CommandGuard([JointLimits(n) for n in JOINT_NAMES])
    for frame in (P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)),                 # full formula matches
                  short_checksum_frame(GOOD),                                                           # short formula
                  P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(coincidence_vals()))):   # both coincide
        dec, err = s.parse_position_reply(frame)
        assert err is None
        sample = v.update_from_decoded(dec, now=1.0)
        assert sample.integrity == "diagnostic" and not sample.training_ok and not sample.motion_ok and not sample.all_valid
        assert all(j.last_valid_time is None for j in sample.joints)   # cache never written
        assert not g.seed_from_sample(sample, now=1.0).accepted
        assert g.guard_sample([2100] * 6, sample, now=1.0).rejected_reason in ("no_valid_seed", "observation_not_usable")
    # and a strict reading afterwards works normally
    dec, _ = P.parse_position_reply(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)))
    ok = v.update_from_decoded(dec, now=1.1)
    assert ok.training_ok and g.seed_from_sample(ok, now=1.15).accepted


def test_update_from_decoded_cannot_be_tricked_by_integrity_argument(capture):
    s = P.DiagnosticSession(policy_from(capture), "leader")
    dec, _ = s.parse_position_reply(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)))
    v = StateValidator(JOINT_NAMES)
    sample = v.update_from_decoded(dec, now=1.0)
    assert sample.integrity == "diagnostic"
    # a foreign object is 'unknown', also never valid
    class Fake:
        raw = tuple(GOOD)
        payload_verified = True
        integrity = "full"
    assert v.update_from_decoded(Fake(), now=1.1).integrity == "unknown"
