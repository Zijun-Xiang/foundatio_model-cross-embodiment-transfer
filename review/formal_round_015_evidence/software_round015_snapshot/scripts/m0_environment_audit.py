"""M0 environment audit - hardware-free.

Records interpreter, torch/CUDA, driver, video backends, installed package lock,
pip check, lerobot imports, config parsing and CLI help snapshot.

Deliberately NEVER opens a serial port, never calls NexArmFollower.connect,
never opens a camera. Serial ports are only enumerated (read-only listing).

Run inside the project venv:
    .venv\\Scripts\\python.exe scripts\\m0_environment_audit.py
Outputs: outputs/m0/environment_report.json plus supporting logs.
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "m0"
OUT.mkdir(parents=True, exist_ok=True)
VENDOR = ROOT / "vendor" / "lerobot-nexarm"
EXPECTED_COMMIT = "1c34c47ad49d139c7d2aa6118d80d2aebb69ecf1"

report: dict = {
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "hardware_connected": False,
    "robot_connect_called": False,
    "serial_ports_opened": False,
    "cameras_opened": False,
    "notes": [
        "This report records software capability only. Nothing here proves the arms, cameras or firmware work.",
        "No access tokens are recorded.",
    ],
}


def run(cmd: list[str], timeout: int = 300, utf8: bool = False) -> dict:
    env = dict(os.environ)
    if utf8:
        # Windows consoles with a GBK code page make lerobot's argparse help crash on U+207B (see finding below)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace", env=env)
        return {"cmd": cmd, "exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as e:  # noqa: BLE001
        return {"cmd": cmd, "exit_code": None, "error": repr(e)}


# ---------------------------------------------------------------- platform
report["platform"] = {
    "os": platform.platform(),
    "machine": platform.machine(),
    "python_version": sys.version,
    "python_executable": sys.executable,
    "in_venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
    "venv_prefix": sys.prefix,
}

# ---------------------------------------------------------------- vendor commit
git = run(["git", "-C", str(VENDOR), "rev-parse", "HEAD"])
head = git.get("stdout", "").strip()
report["vendor_fork"] = {
    "path": str(VENDOR),
    "head": head,
    "expected": EXPECTED_COMMIT,
    "matches_expected": head == EXPECTED_COMMIT,
    "dirty": run(["git", "-C", str(VENDOR), "status", "--porcelain"]).get("stdout", "").strip() != "",
}

# ---------------------------------------------------------------- pyproject extras (R01)
try:
    import tomllib

    pj = tomllib.loads((VENDOR / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pj["project"]["optional-dependencies"]
    report["pyproject"] = {
        "requires_python": pj["project"].get("requires-python"),
        "version": pj["project"].get("version"),
        "extras_defined": sorted(extras),
        "nexarm_extra_defined": "nexarm" in extras,
        "hardware_extra_defined": "hardware" in extras,
        "training_extra_defined": "training" in extras,
        "smolvla_extra_defined": "smolvla" in extras,
        "scripts": sorted(pj["project"].get("scripts", {})),
    }
except Exception:  # noqa: BLE001
    report["pyproject"] = {"error": traceback.format_exc()}

# ---------------------------------------------------------------- torch / cuda
try:
    import torch

    cuda = torch.cuda.is_available()
    info = {
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "cuda_available": cuda,
    }
    if cuda:
        free, total = torch.cuda.mem_get_info(0)
        info.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "vram_total_mib": round(total / 2**20),
                "vram_free_mib_at_audit": round(free / 2**20),
                "note": "Free VRAM is shared with other processes (including WSL jobs); re-check before deployment tests.",
            }
        )
    report["torch"] = info
except Exception:  # noqa: BLE001
    report["torch"] = {"error": traceback.format_exc()}

smi = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"])
report["nvidia_smi"] = {"exit_code": smi.get("exit_code"), "output": smi.get("stdout", "").strip() or smi.get("stderr", "")}

# ---------------------------------------------------------------- package versions
pkgs = [
    "torch", "torchvision", "torchcodec", "transformers", "accelerate", "safetensors", "num2words",
    "numpy", "cv2", "av", "serial", "datasets", "huggingface_hub", "pynput", "deepdiff", "draccus",
    "wandb", "lerobot",
]
versions = {}
for name in pkgs:
    try:
        m = importlib.import_module(name)
        versions[name] = getattr(m, "__version__", "present (no __version__)")
    except Exception as e:  # noqa: BLE001
        versions[name] = f"IMPORT FAILED: {type(e).__name__}: {e}"
report["package_versions"] = versions

# video backends
try:
    import cv2

    bi = cv2.getBuildInformation()
    start = bi.find("Video I/O")
    report["opencv_video_io"] = bi[start : start + 900].strip() if start >= 0 else "section not found"
except Exception:  # noqa: BLE001
    report["opencv_video_io"] = "cv2 unavailable"
try:
    import av

    lv = getattr(av, "library_versions", None)
    report["pyav"] = {"version": av.__version__, "ffmpeg_libs": {k: list(v) for k, v in lv.items()} if lv else None}
except Exception as e:  # noqa: BLE001
    report["pyav"] = f"unavailable: {e}"

# ---------------------------------------------------------------- lerobot imports (no connect)
import_targets = [
    "lerobot",
    "lerobot.motors.nexarm",
    "lerobot.motors.nexarm.nexarm",
    "lerobot.robots.nexarm_follower",
    "lerobot.robots.nexarm_follower.nexarm_follower",
    "lerobot.robots.nexarm_follower.config_nexarm_follower",
    "lerobot.teleoperators.nexarm_leader",
    "lerobot.teleoperators.nexarm_leader.nexarm_leader",
    "lerobot.policies.factory",
    "lerobot.policies.smolvla.configuration_smolvla",
    "lerobot.policies.smolvla.modeling_smolvla",
    "lerobot.policies.smolvla.processor_smolvla",
    "lerobot.policies.act.modeling_act",
    "lerobot.processor",
    "lerobot.datasets.lerobot_dataset",
    "lerobot.scripts.lerobot_train",
    "lerobot.scripts.lerobot_record",
    "lerobot.cameras.opencv",
]
imports = {}
import_log = []
for mod in import_targets:
    t0 = time.perf_counter()
    try:
        importlib.import_module(mod)
        imports[mod] = {"ok": True, "seconds": round(time.perf_counter() - t0, 2)}
        import_log.append(f"OK    {mod}")
    except Exception as e:  # noqa: BLE001
        imports[mod] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        import_log.append(f"FAIL  {mod}\n{traceback.format_exc()}")
report["lerobot_imports"] = imports
(OUT / "import_log.txt").write_text("\n".join(import_log), encoding="utf-8")

# Where does lerobot resolve from? Must be the vendored fork, not an official install.
try:
    import lerobot

    lp = Path(lerobot.__file__).resolve()
    report["lerobot_resolved_from"] = {"path": str(lp), "inside_vendor_fork": str(VENDOR.resolve()).lower() in str(lp).lower()}
except Exception as e:  # noqa: BLE001
    report["lerobot_resolved_from"] = {"error": repr(e)}

# ---------------------------------------------------------------- config parsing
try:
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    raw = json.loads((ROOT / "references" / "smolvla_base_config.json").read_text(encoding="utf-8"))
    raw = {k: v for k, v in raw.items() if k != "type"}
    raw["input_features"] = {k: PolicyFeature(type=FeatureType[v["type"]], shape=tuple(v["shape"])) for k, v in raw["input_features"].items()}
    raw["output_features"] = {k: PolicyFeature(type=FeatureType[v["type"]], shape=tuple(v["shape"])) for k, v in raw["output_features"].items()}
    raw["device"] = "cpu"
    cfg = SmolVLAConfig(**raw)
    report["smolvla_config_parse"] = {
        "ok": True,
        "input_features": {k: list(v.shape) for k, v in cfg.input_features.items()},
        "output_features": {k: list(v.shape) for k, v in cfg.output_features.items()},
        "max_state_dim": cfg.max_state_dim,
        "max_action_dim": cfg.max_action_dim,
        "chunk_size": cfg.chunk_size,
        "n_action_steps": cfg.n_action_steps,
        "empty_cameras": cfg.empty_cameras,
        "vlm_model_name": cfg.vlm_model_name,
    }
except Exception:  # noqa: BLE001
    report["smolvla_config_parse"] = {"ok": False, "error": traceback.format_exc()}

try:
    from lerobot.robots.nexarm_follower.config_nexarm_follower import NexArmFollowerConfig

    fc = NexArmFollowerConfig(port="COM_PLACEHOLDER")
    report["nexarm_follower_config_defaults"] = {
        "baudrate": fc.baudrate,
        "motion_acc": fc.motion_acc,
        "motion_speed": fc.motion_speed,
        "disable_torque_on_disconnect": fc.disable_torque_on_disconnect,
        "note": "Config object only; no bus created, no port opened.",
    }
except Exception:  # noqa: BLE001
    report["nexarm_follower_config_defaults"] = {"error": traceback.format_exc()}

# ---------------------------------------------------------------- serial port enumeration (read-only)
try:
    from serial.tools import list_ports

    ports = [{"device": p.device, "description": p.description, "hwid": p.hwid, "vid": p.vid, "pid": p.pid} for p in list_ports.comports()]
    report["serial_ports_enumerated"] = {"count": len(ports), "ports": ports, "note": "Enumeration only; no port was opened."}
except Exception as e:  # noqa: BLE001
    report["serial_ports_enumerated"] = {"error": repr(e)}

# ---------------------------------------------------------------- CLI help + pip
py = sys.executable
cli_gbk = run([py, "-m", "lerobot.scripts.lerobot_train", "--help"], timeout=600)
cli = run([py, "-m", "lerobot.scripts.lerobot_train", "--help"], timeout=600, utf8=True)
(OUT / "lerobot_train_help.txt").write_text((cli.get("stdout") or "") + (cli.get("stderr") or ""), encoding="utf-8")
report["lerobot_train_help"] = {
    "exit_code_default_console_encoding": cli_gbk.get("exit_code"),
    "default_console_failure": "UnicodeEncodeError" in (cli_gbk.get("stderr") or ""),
    "exit_code_with_PYTHONUTF8": cli.get("exit_code"),
    "snapshot": "outputs/m0/lerobot_train_help.txt",
    "chars": len(cli.get("stdout") or ""),
    "finding": "On this Windows/GBK console lerobot-train --help raises UnicodeEncodeError unless PYTHONUTF8=1; all project launch scripts must set it.",
}

pc = run([py, "-m", "pip", "check"], timeout=600)
(OUT / "pip_check.txt").write_text((pc.get("stdout") or "") + (pc.get("stderr") or ""), encoding="utf-8")
report["pip_check"] = {"exit_code": pc.get("exit_code"), "output_file": "outputs/m0/pip_check.txt", "first_lines": (pc.get("stdout") or "").splitlines()[:10]}

fr = run([py, "-m", "pip", "freeze", "--all"], timeout=600)
(OUT / "requirements.lock.txt").write_text(fr.get("stdout") or "", encoding="utf-8")
report["lock_file"] = {"path": "outputs/m0/requirements.lock.txt", "packages": len((fr.get("stdout") or "").splitlines())}

(OUT / "environment_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: report[k] for k in ["platform", "vendor_fork", "torch", "lerobot_resolved_from", "pip_check", "lerobot_train_help"]}, indent=2, default=str, ensure_ascii=False))
failed = [m for m, r in imports.items() if not r["ok"]]
print("IMPORT FAILURES:", failed or "none")
sys.exit(1 if failed else 0)
