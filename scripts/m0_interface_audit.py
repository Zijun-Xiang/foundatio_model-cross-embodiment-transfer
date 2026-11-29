"""M0 interface audit: static (AST / text) and offline (fake bus) checks of the vendored driver.

Reproduces R01-R05 and SUP-01/02/04 against the real vendored modules WITHOUT any hardware:
  * no pyserial port is opened; NexArmMotorsBus is replaced by an in-memory FakeBus
  * NexArmFollower.connect is exercised only against the FakeBus to show it enables torque
  * no camera is opened (empty camera config)

Run:  .venv\\Scripts\\python.exe scripts\\m0_interface_audit.py
Out:  outputs/m0/interface_audit.json
"""
from __future__ import annotations

import ast
import json
import os
import struct
import sys
import tempfile
import time
import tomllib
import traceback
from pathlib import Path

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default="interface_audit.json", help="output file name under outputs/m0 (use a new name per round)")
_ARGS = _ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "lerobot-nexarm"
SRC = VENDOR / "src" / "lerobot"
OUT = ROOT / "outputs" / "m0"
OUT.mkdir(parents=True, exist_ok=True)

# Calibration files must never land in the user's real cache during an audit.
_tmp = tempfile.mkdtemp(prefix="nexarm_audit_calib_")
os.environ["HF_LEROBOT_CALIBRATION"] = _tmp

sys.path.insert(0, str(ROOT / "src"))

results: dict[str, dict] = {}
meta = {
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "hardware_connected": False,
    "serial_ports_opened": False,
    "real_connect_called": False,
    "fake_bus_used": True,
    "vendor_commit_expected": "1c34c47ad49d139c7d2aa6118d80d2aebb69ecf1",
}


def record(key: str, **kw) -> None:
    results[key] = kw
    status = kw.get("status", "?")
    print(f"[{status:>22}] {key}: {kw.get('title', '')}")


def src_text(rel: str) -> str:
    return (SRC / rel).read_text(encoding="utf-8")


def func_source(module_text: str, cls: str | None, fn: str) -> str:
    tree = ast.parse(module_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            if cls is None:
                return ast.get_source_segment(module_text, node) or ""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == fn:
                    return ast.get_source_segment(module_text, sub) or ""
    raise KeyError(f"{cls}.{fn}")


# ------------------------------------------------------------------ fake bus
class FakeBus:
    """In-memory stand-in for NexArmMotorsBus. Records every call; never touches a port."""

    def __init__(self, replies: list[list[int]]):
        self.replies = list(replies)
        self.calls: list[tuple] = []
        self._connected = False
        self.port = "FAKE"

    @property
    def is_connected(self):
        return self._connected

    def connect(self):
        self._connected = True
        self.calls.append(("connect",))

    def disconnect(self):
        self._connected = False
        self.calls.append(("disconnect",))

    def enter_lerobot_mode(self):
        self.calls.append(("enter_lerobot_mode",))

    def exit_lerobot_mode(self):
        self.calls.append(("exit_lerobot_mode",))

    def write_motion_params(self, acc, speed=0):
        self.calls.append(("write_motion_params", acc, speed))

    def set_torque(self, enable):
        self.calls.append(("set_torque", bool(enable)))

    def read_positions(self, retries=3):
        self.calls.append(("read_positions",))
        if not self.replies:
            raise TimeoutError("fake: no reply")
        return list(self.replies.pop(0))

    def write_positions(self, positions):
        self.calls.append(("write_positions", list(positions)))


# ------------------------------------------------------------------ R01 extras
try:
    pj = tomllib.loads((VENDOR / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pj["project"]["optional-dependencies"]
    readme = (VENDOR / "README.md").read_text(encoding="utf-8")
    record(
        "R01",
        title="README recommends .[nexarm]; pyproject has no such extra",
        method="static: tomllib + README text",
        readme_mentions_nexarm_extra='".[nexarm]"' in readme or ".[nexarm]" in readme,
        nexarm_extra_defined="nexarm" in extras,
        used_extras_defined={k: k in extras for k in ("hardware", "training", "smolvla")},
        status="confirmed_static",
        closure_requires="import + config parse + offline sample run in the pinned env (see environment_report.json and offline_smolvla_report.json)",
    )
except Exception:  # noqa: BLE001
    record("R01", title="pyproject check failed", status="error", error=traceback.format_exc())

# ------------------------------------------------------------------ R02 CMD56 comment conflict
try:
    motors_txt = src_text("motors/nexarm/nexarm.py")
    line_const = next(l.strip() for l in motors_txt.splitlines() if "CMD_SET_MOTION_PARAMS = 56" in l)
    doc = func_source(motors_txt, "NexArmMotorsBus", "write_motion_params")
    record(
        "R02",
        title="CMD 56 speed/acc semantics: constant comment vs docstring conflict",
        method="static: text of nexarm.py",
        constant_comment=line_const,
        docstring_claims_applied_each_cmd97="applied each CMD 97" in doc or "applied to every CMD 97" in doc,
        config_default_speed_note="README: speed 0 = no limit; default motion_speed 2000, motion_acc 100",
        status="confirmed_static_conflict",
        closure_requires="firmware source/version match + on-site low-speed test log; until then software rate limiting via nexarm_transfer.command_guard is mandatory and CMD 56 is NOT trusted",
    )
except Exception:  # noqa: BLE001
    record("R02", title="text check failed", status="error", error=traceback.format_exc())

# ------------------------------------------------------------------ R03 connect enables torque (fake bus)
try:
    from lerobot.robots.nexarm_follower.config_nexarm_follower import NexArmFollowerConfig
    from lerobot.robots.nexarm_follower.nexarm_follower import NexArmFollower

    cfg = NexArmFollowerConfig(port="FAKE", id="audit_fake")
    fol = NexArmFollower(cfg)
    fb = FakeBus(replies=[[2048] * 6])
    fol.bus = fb  # replace the real (unopened) bus before any connect
    assert not fol.is_connected
    fol.connect(calibrate=False)  # against FakeBus only
    connect_calls = list(fb.calls)
    fol.disconnect()
    disconnect_calls = fb.calls[len(connect_calls):]
    follower_txt = src_text("robots/nexarm_follower/nexarm_follower.py")
    calib_src = func_source(follower_txt, "NexArmFollower", "calibrate")
    record(
        "R03",
        title="connect() -> configure() -> write_motion_params + set_torque(True); disconnect() may disable torque",
        method="offline: NexArmFollower driven by FakeBus (no serial)",
        connect_call_sequence=connect_calls,
        disconnect_call_sequence=disconnect_calls,
        torque_enabled_during_connect=("set_torque", True) in connect_calls,
        torque_disabled_during_disconnect=("set_torque", False) in disconnect_calls,
        calibrate_writes_constants_only=("POSITION_MIN" in calib_src and "POSITION_MAX" in calib_src and "read_positions" not in calib_src),
        calibration_dir_used_for_audit=_tmp,
        status="confirmed_offline",
        closure_requires="on-site enable/stop procedure, measured per-joint limits table, gravity-drop handling verified with the user present",
    )
except Exception:  # noqa: BLE001
    record("R03", title="fake-bus connect check failed", status="error", error=traceback.format_exc())

# ------------------------------------------------------------------ R04 leader already maps (fake bus)
try:
    from lerobot.motors.nexarm.nexarm import map_leader_to_follower
    from lerobot.teleoperators.nexarm_leader.config_nexarm_leader import NexArmLeaderConfig
    from lerobot.teleoperators.nexarm_leader.nexarm_leader import NexArmLeader

    from nexarm_transfer.contracts import JOINT_NAMES, looks_double_mapped, map_leader_once

    sample = [1000, 1000, 2000, 3000, 2048, 1848]
    lcfg = NexArmLeaderConfig(port="FAKE", id="audit_fake_leader")
    leader = NexArmLeader(lcfg)
    lb = FakeBus(replies=[sample])
    leader.bus = lb
    leader.connect(calibrate=False)
    act = leader.get_action()
    leader.disconnect()
    got = [int(act[f"{n}.pos"]) for n in JOINT_NAMES]
    expected = map_leader_to_follower(sample)
    record(
        "R04",
        title="NexArmLeader.get_action already returns mapped follower targets; mapping must not be applied again",
        method="offline: NexArmLeader driven by FakeBus + known sample",
        raw_leader=sample,
        get_action_output=got,
        vendor_map_output=expected,
        project_map_output=map_leader_once(sample),
        leader_output_equals_single_mapping=(got == expected == map_leader_once(sample)),
        double_mapping_detectable=looks_double_mapped(sample, map_leader_once(expected)),
        leader_connect_calls=lb.calls[:3],
        status="confirmed_offline",
        closure_requires="on-site direction check of every joint with the user present (R04 close condition)",
    )
except Exception:  # noqa: BLE001
    record("R04", title="fake-bus leader check failed", status="error", error=traceback.format_exc())

# ------------------------------------------------------------------ R05 / SUP-04 static factory behaviour
try:
    fac = src_text("policies/factory.py")
    mp = func_source(fac, None, "make_policy")
    mpp = func_source(fac, None, "make_pre_post_processors")
    pre_branch = mpp[mpp.find("if pretrained_path:"): mpp.find("if pretrained_path:") + 1600]
    record(
        "R05_SUP04_static",
        title="make_policy fills input_features only when empty; pretrained processor branch ignores dataset_stats",
        method="static: AST source of factory.py",
        make_policy_has_if_not_input_features="if not cfg.input_features:" in mp,
        make_policy_always_overwrites_output_features="cfg.output_features = {" in mp,
        pretrained_branch_passes_dataset_stats_to_from_pretrained=("dataset_stats" in pre_branch.split("PolicyProcessorPipeline.from_pretrained")[1][:600]) if "PolicyProcessorPipeline.from_pretrained" in pre_branch else None,
        pretrained_branch_passes_overrides=("preprocessor_overrides" in pre_branch),
        status="confirmed_static",
        closure_requires="behavioural check with the real model in offline_smolvla_report.json plus 12-dim batch/round-trip/save-reload with real target data (M3/M4)",
    )
except Exception:  # noqa: BLE001
    record("R05_SUP04_static", title="factory static check failed", status="error", error=traceback.format_exc())

# ------------------------------------------------------------------ SUP-01 get_observation substitution (fake bus)
try:
    cfg = NexArmFollowerConfig(port="FAKE", id="audit_fake2")
    fol = NexArmFollower(cfg)
    fb = FakeBus(replies=[[2048] * 6, [0] * 6, [4095] * 6])
    fol.bus = fb
    fol.connect(calibrate=False)
    def obs(f):
        d = f.get_observation()  # exactly one bus read per call
        return [d[f"{n}.pos"] for n in JOINT_NAMES]

    o0, o1, o2 = obs(fol), obs(fol), obs(fol)
    fb.replies = [[2048] * 6]
    fol.disconnect()
    # reconnect: cache survives
    fb.replies = [[0] * 6]
    fol.connect(calibrate=False)
    o_reconnect = obs(fol)
    fb.replies = [[2048] * 6]
    fol.disconnect()
    # fresh instance, first frame corrupt
    fol2 = NexArmFollower(NexArmFollowerConfig(port="FAKE", id="audit_fake3"))
    fb2 = FakeBus(replies=[[0] * 6, [2048] * 6])
    fol2.bus = fb2
    fol2.connect(calibrate=False)
    first = obs(fol2)
    fol2.disconnect()

    from nexarm_transfer.state_validity import StateValidator

    class Clk:
        t = 0.0

        def __call__(self):
            return self.t

    clk = Clk()
    sv = StateValidator(JOINT_NAMES, clock=clk, max_stale_s=1.0)
    fixed = []
    for raw in ([2048] * 6, [0] * 6, [4095] * 6):
        s = sv.update(raw)
        fixed.append({"raw": raw[0], "value": s.values()[0], "valid": s.joints[0].valid, "substituted": s.joints[0].substituted, "last_valid_time": s.joints[0].last_valid_time})
        clk.t += 0.05
    sv.reset()
    s = sv.update([0] * 6)
    fixed_first_after_reset = {"value": s.values()[0], "usable": s.usable, "reason": s.joints[0].reason}
    # round 2: clock and integrity propagation
    sv.reset()
    clk.t = 100.0
    sv.update([2048] * 6)
    s_nan = sv.update([2100] * 6, now=float("nan"))
    s_back = sv.update([2100] * 6, now=99.0)
    s_weak = sv.update([2100] * 6, now=100.05, integrity="legacy_short")
    fixed_round2 = {
        "nan_clock": {"clock_ok": s_nan.clock_ok, "usable": s_nan.usable, "reason": s_nan.joints[0].reason},
        "backwards_clock": {"clock_ok": s_back.clock_ok, "usable": s_back.usable, "last_valid_time": s_back.joints[0].last_valid_time},
        "weak_integrity": {"integrity": s_weak.integrity, "valid": s_weak.joints[0].valid, "motion_ok": s_weak.motion_ok, "training_ok": s_weak.training_ok, "value": s_weak.values()[0]},
    }

    record(
        "SUP-01",
        title="vendor get_observation substitutes corrupt reads silently; first frame and reconnect are unprotected",
        method="offline: NexArmFollower driven by FakeBus with scripted 2048 -> 0 -> 4095 and corrupt-first-frame sequences",
        vendor_sequence_2048_0_4095=[o0[0], o1[0], o2[0]],
        vendor_returns_no_validity_flag=all(isinstance(v, float) for v in o0),
        vendor_first_frame_zero_returned_as_is=first[0] == 0.0,
        vendor_cache_survives_reconnect=o_reconnect[0] == 2048.0,
        project_fix_sequence=fixed,
        project_fix_first_after_reset=fixed_first_after_reset,
        project_fix_round2_clock_and_integrity=fixed_round2,
        project_fix_tests="tests/test_state_validity.py",
        status="reproduced_and_fixed_offline",
        closure_requires="integration of StateValidator into the project follower wrapper (M2) and fault-injection log on real serial replies with the user present",
    )
except Exception:  # noqa: BLE001
    record("SUP-01", title="fake-bus observation check failed", status="error", error=traceback.format_exc())

# ------------------------------------------------------------------ SUP-02 frame validation (pure functions + bus subclass with fake _send)
try:
    from lerobot.motors.nexarm import nexarm as VM

    from nexarm_transfer import protocol as P

    payload = b"".join(struct.pack("<h", v) for v in [2048] * 6)

    class BusWithFakeSend(VM.NexArmMotorsBus):
        def __init__(self, reply):
            super().__init__(port="FAKE")
            self._reply = reply

        def _send(self, frame, expect_reply=True, reply_timeout=0.1):
            return self._reply

    wrong_cmd = BusWithFakeSend((VM.CMD_TORQUE, payload)).read_positions()
    extra_bytes = BusWithFakeSend((VM.CMD_READ_POS, payload + b"\x07\x07")).read_positions()
    body = bytes([0xFF, 14, VM.CMD_READ_POS]) + payload
    short_frame = bytearray(b"\xff\xff" + body + bytes([(~sum(body[:3])) & 0xFF]))
    short_frame[6] ^= 0x10  # corrupt joint 0 payload
    vendor_short_ok = VM.parse_frame(bytes(short_frame)) is not None
    good = VM.build_frame(0xFF, VM.CMD_READ_POS, payload)
    record(
        "SUP-02",
        title="vendor read_positions ignores reply cmd and extra bytes; parse_frame accepts short checksum that does not cover the payload",
        method="offline: NexArmMotorsBus subclass with fake _send (no port) + parse_frame pure function",
        vendor_accepts_cmd98_as_positions=wrong_cmd == [2048] * 6,
        vendor_accepts_14_byte_payload=extra_bytes == [2048] * 6,
        vendor_accepts_corrupted_payload_with_short_checksum=vendor_short_ok,
        vendor_good_frame_parses=VM.parse_frame(good) is not None,
        project_strict_rejects={
            "cmd98": str(P.parse_position_reply(P.build_frame(0xFF, P.CMD_TORQUE, payload))[1]),
            "14_bytes": str(P.parse_position_reply(P.build_frame(0xFF, P.CMD_READ_POS, payload + b"\x07\x07"))[1]),
            "short_checksum_corrupt": str(P.parse_position_reply(bytes(short_frame))[1]),
            "good_frame": str(P.parse_position_reply(good)[1]),
        },
        project_fix_tests="tests/test_protocol.py",
        legacy_short_checksum_policy="disabled unless allow_legacy_short_checksum=True AND a legacy_reason (firmware evidence) is given",
        status="reproduced_and_fixed_offline",
        closure_requires="capture of real reply frames from the delivered firmware (command code, length, checksum kind) with the user present; firmware fix preferred",
    )
except Exception:  # noqa: BLE001
    record("SUP-02", title="frame check failed", status="error", error=traceback.format_exc())

# ------------------------------------------------------------------ hardware-only items
for key, title in [
    ("R06", "A/B/C protocol, episode-level split, binary success metric: design only, no experiments yet"),
    ("R07", "bench/cradle: parametric CAD + coupons generated (cad/out); no print, fit or load test"),
    ("R08", "multi-camera timing: no capture code run; needs devices"),
    ("SUP-03", "source/target action semantics: contract + one-time mapping implemented (nexarm_transfer.contracts); source checkpoint embodiment provenance NOT established"),
    ("SUP-05", "A/B parameter provenance: not started (M4)"),
    ("SUP-06", "print fit and load bearing: not started beyond geometry generation"),
]:
    record(key, title=title, method="n/a this round", status="open_not_verifiable_offline")

out = {"meta": meta, "results": results}
(OUT / _ARGS.out).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
errors = [k for k, v in results.items() if v.get("status") == "error"]
print("errors:", errors or "none")
sys.exit(1 if errors else 0)
