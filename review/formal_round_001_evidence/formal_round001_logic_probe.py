from __future__ import annotations
import ast
import dataclasses
import json
from pathlib import Path
import struct
import sys

ROOT = Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK / 'formal_round001_snapshot/src'))
from nexarm_transfer.command_guard import CommandGuard, JointLimits
from nexarm_transfer.state_validity import StateValidator
from nexarm_transfer import protocol as P

result = {'scope': 'pure offline functions; no serial/camera/device access', 'guard': {}, 'state': {}, 'protocol': {}}
def make_guard():
    return CommandGuard([JointLimits('j', lo=1000, hi=3000, measured=True)])
for name, age in [('nan_age', float('nan')), ('negative_age', -1.0), ('negative_infinite_age', -float('inf'))]:
    guard = make_guard(); guard.reset([2000])
    result['guard'][name] = dataclasses.asdict(guard.guard([2100], age, True))
guard = make_guard(); guard.reset()
result['guard']['unseeded'] = dataclasses.asdict(guard.guard([3000], 0.0, True))
guard = make_guard(); guard.reset([100])
result['guard']['seed_below_limit'] = dataclasses.asdict(guard.guard([2000], 0.0, True))
guard = make_guard(); guard.reset([])
try: guard.guard([2000], 0.0, True)
except Exception as e: result['guard']['short_seed'] = {'exception': type(e).__name__, 'message': str(e)}

validator = StateValidator(['j'])
validator.update([2048], now=100.0)
result['state']['clock_rollback_substitutes'] = dataclasses.asdict(validator.update([0], now=99.0))
for name, t in [('nan_time', float('nan')), ('infinite_time', float('inf'))]:
    validator = StateValidator(['j'])
    sample = validator.update([2048], now=t)
    result['state'][name] = {'all_valid': sample.all_valid, 'usable': sample.usable, 'last_valid_time_finite': __import__('math').isfinite(sample.joints[0].last_valid_time)}

raw = [2048] * 5 + [2000]
payload = struct.pack('<6h', *raw)
body = bytes([255, 14, 96]) + payload
frame = bytearray(P.HEADER + body + bytes([P.full_checksum(body[:3])]))
frame[5] ^= 2  # avoid an accidental modulo-256 collision between full and short checksums
for name, reason in [('whitespace_reason', ' '), ('unverified_reason', 'test')]:
    dec, error = P.parse_position_reply(bytes(frame), allow_legacy_short_checksum=True, legacy_reason=reason)
    result['protocol'][name] = {'error': error, 'raw': dec.raw if dec else None, 'all_in_range': dec.all_in_range if dec else None, 'checksum_kind_exposed': hasattr(dec, 'checksum_kind')}
dec, error = P.parse_position_reply(bytes(frame))
result['protocol']['default_rejection'] = str(error)
assert result['guard']['seed_below_limit']['sent'] == (250,)
assert result['guard']['unseeded']['sent'] == (3000,)
assert result['state']['clock_rollback_substitutes']['usable']
assert result['protocol']['whitespace_reason']['raw'][0] == 2050
assert dec is None and error == P.FrameError.LEGACY_SHORT_CHECKSUM_REJECTED
(WORK / 'formal_round001_logic_results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
