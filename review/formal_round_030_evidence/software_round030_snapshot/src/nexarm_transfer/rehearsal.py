"""Deterministic synthetic capture rehearsal (fake cameras with synthetic image payloads + two fake-bus GuardedFollowers) used by
the offline diagnostics (round 30). Mirrors the test fixture of tests/test_bundle_recorder.py so that scripts can build the same
verified dataset outside pytest. SYNTHETIC ONLY: no hardware, no real images, synthetic action."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .bundle_recorder import EpisodeRecorder, synthetic_image
from .capture import CaptureManager, FakeFrameSource, regular_schedule
from .command_guard import JointLimits
from .contracts import JOINT_NAMES
from .fake_bus import FakeClock, FakeFrameBus, good_frame
from .guarded_follower import GuardedFollower

FPS = 20
SHAPE = (24, 32, 3)
ZED_MODES = [{"width": 1280, "height": 720, "fps": 30, "pixel_format": "BGRA"}]
WRIST_MODES = [{"width": 640, "height": 480, "fps": 30, "pixel_format": "MJPG"}]
GROUPS = {"zed": ["zed_left", "zed_right"], "wrist_left": ["wrist_left"], "wrist_right": ["wrist_right"]}
ROLES = ("zed_left", "zed_right", "wrist_left", "wrist_right")
CAM_KEYS = {"zed_left": "observation.images.zed_left", "wrist_left": "observation.images.wrist_left", "wrist_right": "observation.images.wrist_right"}
IDENT = {"zed_left": "ZED-SN-0001-L", "zed_right": "ZED-SN-0001-R", "wrist_left": "usb-1.2:wrist", "wrist_right": "usb-1.3:wrist"}
OFFSETS = {"zed_left": (0.0, 5.0), "zed_right": (0.0, 5.0), "wrist_left": (0.004, 0.0), "wrist_right": (0.011, 0.0)}


def first_mode(role, modes):
    return modes[0]


def imaged(role: str, schedule, bad_payload: bool = False):
    return [dataclasses.replace(f, payload=("img", f.seq) if bad_payload else synthetic_image(IDENT[role], f.seq, SHAPE)) for f in schedule]


def sched(role: str, start: float, n: int = 400):
    off, dev = OFFSETS[role]
    return regular_schedule(start_s=start + off, fps=FPS, n=n, device_offset_s=dev)


def rig(clk, start: float, n: int = 400, stall: dict | None = None, bad_payload_roles=()):
    srcs = []
    for role, modes in (("zed_left", ZED_MODES), ("zed_right", ZED_MODES), ("wrist_left", WRIST_MODES), ("wrist_right", WRIST_MODES)):
        s = imaged(role, sched(role, start, n), bad_payload=role in bad_payload_roles)
        if stall and role in stall:
            a, b = stall[role]
            s = [f for f in s if not (a <= f.available_at_s < b)]
        srcs.append(FakeFrameSource(IDENT[role], role, modes, s, clk))
    return CaptureManager(srcs, GROUPS, clock=clk, wall_clock=lambda: 1.7e9 + clk())


class FakeArm:
    """A GuardedFollower on a FakeFrameBus whose CMD 96 replies follow a smooth synthetic trajectory (no robot semantics)."""

    def __init__(self, clk, seed: int, n_reads: int = 2000, joint_names=JOINT_NAMES):
        self.rng = np.random.default_rng(seed)
        self.pos = self.rng.uniform(1500, 2500, size=6).round().astype(int)
        self.names = tuple(joint_names)
        self.bus = FakeFrameBus([self._reply for _ in range(n_reads)])
        self.f = GuardedFollower(self.bus, self.names, [JointLimits(n) for n in self.names], clock=clk, validator_kwargs={"max_stale_s": 1.0}, guard_kwargs={"max_delta_per_tick": 100, "max_observation_age_s": 0.5})
        self.f.connect()

    def _reply(self, _bus):
        self.pos = np.clip(self.pos + self.rng.integers(-3, 4, size=6), 0, 4095)
        return good_frame(tuple(int(v) for v in self.pos))


def synthetic_rehearsal(root: Path, episodes=((100.0, 30), (200.0, 14)), stall: dict | None = None, train=(0,), fps: int = FPS, max_age: float = 0.06, seed: int = 0):
    """ONE CaptureManager and two FakeArms; one capture session per episode (close_all / open_all between episodes); ticks every
    1/fps, 20 ms after the nominal frame time; both arms read right after the selection. Returns (recorder, tick log)."""
    rng = np.random.default_rng(seed)
    rec = EpisodeRecorder(root, fps, CAM_KEYS, ROLES, max_age, image_shape=SHAPE)
    log = []
    clk = FakeClock(episodes[0][0] - 0.01)
    cm = rig(clk, episodes[0][0], stall=stall)
    arms = {"left": FakeArm(clk, 1), "right": FakeArm(clk, 2)}
    for k, (start, n_ticks) in enumerate(episodes):
        clk.t = start - 0.01
        if k > 0:
            for role, src in cm.sources.items():
                src.extend(imaged(role, sched(role, start)))
        cm.open_all(first_mode)
        rec.start_episode()
        base = rng.uniform(1000, 3000, size=12)
        for i in range(n_ticks):
            clk.t = start + i / fps + 0.02
            cm.poll()
            b = cm.select_for_tick(clk.t - 0.005, max_age, max_skew_s=0.05)
            action = base + rng.normal(0, 10, 12) + i
            samples = {a: arm.f.read_state() for a, arm in arms.items()}
            ok, why = rec.record_tick(b, action=action, state_samples=samples)
            log.append({"start": start, "tick": i, "complete": b["complete"], "accepted": ok, "reasons": why})
        rec.end_episode()
        cm.close_all()
    rec.finalize(list(train), parameters={"rehearsal_seed": seed, "episodes": list(map(list, episodes)), "stall": stall})
    return rec, log
