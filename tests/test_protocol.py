"""Offline frame-validation tests (SUP-02). No serial port is touched."""
import struct

import pytest

from nexarm_transfer import protocol as P


def positions_payload(vals):
    return b"".join(struct.pack("<h", v) for v in vals)


GOOD = [2048, 2048, 2048, 2048, 2048, 2000]


def test_good_reply_parses_with_full_checksum():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD))
    dec, err = P.parse_position_reply(frame)
    assert err is None
    assert dec.raw == tuple(GOOD)
    assert dec.all_in_range


def test_wrong_command_code_rejected():
    # vendor read_positions would accept this (it never checks cmd)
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


def test_corrupted_payload_byte_rejected_under_full_checksum():
    frame = bytearray(P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload(GOOD)))
    frame[6] ^= 0x10  # flip a bit inside joint 0
    dec, err = P.parse_position_reply(bytes(frame))
    assert dec is None and err == P.FrameError.BAD_CHECKSUM


def test_legacy_short_checksum_rejected_by_default():
    body = bytes([P.SYSTEM_ID, 14, P.CMD_READ_POS]) + positions_payload(GOOD)
    short = P.full_checksum(body[:3])
    frame = P.HEADER + body + bytes([short])
    dec, err = P.parse_position_reply(frame)
    assert dec is None and err == P.FrameError.LEGACY_SHORT_CHECKSUM_REJECTED
    # flag without a reason is ignored
    dec, err = P.parse_position_reply(frame, allow_legacy_short_checksum=True)
    assert err == P.FrameError.LEGACY_SHORT_CHECKSUM_REJECTED


def test_legacy_short_checksum_cannot_protect_payload_even_when_allowed():
    """Documents WHY the legacy mode is dangerous: payload corruption is invisible to the short checksum."""
    body = bytes([P.SYSTEM_ID, 14, P.CMD_READ_POS]) + positions_payload(GOOD)
    short = P.full_checksum(body[:3])
    frame = bytearray(P.HEADER + body + bytes([short]))
    frame[6] ^= 0x10
    dec, err = P.parse_position_reply(bytes(frame), allow_legacy_short_checksum=True, legacy_reason="firmware X captured on site")
    assert err is None and dec.raw[0] != GOOD[0]  # accepted, and wrong -> must stay opt-in with evidence


def test_out_of_range_values_reported_not_clamped():
    frame = P.build_frame(P.SYSTEM_ID, P.CMD_READ_POS, positions_payload([-1, 5000, 2048, 2048, 2048, 2048]))
    dec, err = P.parse_position_reply(frame)
    assert err is None
    assert dec.raw[:2] == (-1, 5000)
    assert dec.in_range[:2] == (False, False)
    assert not dec.all_in_range


def test_bad_header_and_too_short():
    assert P.parse_frame_strict(b"\x00\xff\xff\x02\x60\x00")[1] == P.FrameError.BAD_HEADER
    assert P.parse_frame_strict(b"\xff\xff\x01")[1] == P.FrameError.TOO_SHORT


def test_decode_requires_exact_length():
    with pytest.raises(ValueError):
        P.decode_positions(b"\x00" * 11)
