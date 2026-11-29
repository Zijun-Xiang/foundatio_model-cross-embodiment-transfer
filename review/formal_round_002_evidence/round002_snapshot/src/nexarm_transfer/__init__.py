"""nexarm_transfer - project adaptation layer on top of the vendored Hiwonder lerobot-nexarm fork.

Scope of this package (M0/M2 preparation, offline only):
  protocol.py        strict CommProtocol frame validation (SUP-02)
  state_validity.py  raw / valid / last-valid-time contract for joint readings (SUP-01)
  command_guard.py   NaN/Inf/range/rate limiting for outgoing targets (guide section 3)
  contracts.py       single-arm 6 / dual-arm 12 naming, one-time leader mapping, MEAN_STD
                     normalization round trip and 32-dim padding (SUP-03 / SUP-04 / R04 / R05)

Nothing in this package opens a serial port, imports pyserial, or calls any robot
connect method. The vendored driver stays untouched under vendor/; fixes live here.
"""

__all__ = ["protocol", "state_validity", "command_guard", "contracts"]
__version__ = "0.0.1"
