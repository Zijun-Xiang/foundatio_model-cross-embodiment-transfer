"""M0 offline SmolVLA sample check (real model, synthetic batch, no robot, no cameras). Round 6.

What it does
  1. snapshot_download lerobot/smolvla_base at the pinned revision (json + safetensors only)
  2. SmolVLAPolicy.from_pretrained -> record missing / unexpected keys explicitly (lerobot loads strict=False)
  3. make_pre_post_processors(pretrained_path=...) with a DELIBERATELY WRONG dataset_stats
     -> shows the pretrained branch ignores dataset_stats and records which stat keys it carries (SUP-04)
  4. one synthetic batch (3 cameras, 6-dim raw state, task string) -> preprocessor -> predict_action_chunk
     with a fixed noise tensor -> postprocessor ; records shape / time / VRAM
  5. save policy + processors + target12 processors into a per-run directory, write an ARTEFACT MANIFEST
     (sha256 of model, config, processor configs + stats, inputs, references), then re-run this script with
     --replay in a FRESH PROCESS bound to the same run_id; the replay re-hashes the COMPLETE file set it is
     about to read, verifies it against the parent's manifest (keys, hashes, processor state_file closure)
     BEFORE loading, then reloads everything and compares the action chunk and the 12-dim processor outputs
  6. acceptance: nexarm_transfer.offline_acceptance decides ok / exit code from explicit, typed criteria.
     Any failure -> ok=false and exit code 1.
  --evaluate-only PRIMARY.json [REPLAY.json] re-runs the acceptance path on existing reports (no torch):
     used by the fault-injection tests to prove main() fails end to end.

What it does NOT show: anything about NexArm semantics, task success or transfer.

Run:  set PYTHONUTF8=1 && .venv\\Scripts\\python.exe scripts\\m0_offline_smolvla_check.py [--device cuda|cpu]
Out:  outputs/m0/smolvla_runs/<run_id>/{primary_report.json, replay_report.json, artifact_manifest.json, ...}
      outputs/m0/offline_smolvla_latest.json  (pointer to the latest run)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "m0"
RUNS = OUT / "smolvla_runs"
MODEL_ID = "lerobot/smolvla_base"
REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
sys.path.insert(0, str(ROOT / "src"))

from nexarm_transfer.offline_acceptance import PROCESSOR_CONFIG_NAMES, REQUIRED_ARTEFACT_KEYS, AcceptanceCriteria, evaluate_primary, evaluate_replay  # noqa: E402

CRITERIA = AcceptanceCriteria(expected_revision=REVISION)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artefact_manifest(run_dir: Path) -> dict[str, str]:
    """sha256 of every file under reload_test/ and target12/ plus the top-level inputs/references, keyed by relative path."""
    man: dict[str, str] = {}
    for sub in ("reload_test", "target12"):
        d = run_dir / sub
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.is_file():
                    man[f"{sub}/{f.name}"] = sha256_file(f)
    for name in ("offline_batch.pt", "offline_actions.pt", "target12_batch.pt"):
        f = run_dir / name
        if f.is_file():
            man[name] = sha256_file(f)
    return man


def processor_state_files(run_dir: Path, manifest: dict[str, str]) -> dict[str, list[str]]:
    """{processor config key: [state_file keys]} derived from the configs' own `state_file` references (FR4-04).
    A referenced file that is not in the manifest is still listed (the acceptance rejects it as unresolved)."""
    out: dict[str, list[str]] = {}
    for key in sorted(manifest):
        if key.rsplit("/", 1)[-1] not in PROCESSOR_CONFIG_NAMES:
            continue
        sub = key.rsplit("/", 1)[0] if "/" in key else ""
        refs: list[str] = []
        try:
            cfg = json.loads((run_dir / key).read_text(encoding="utf-8"))
            for step in cfg.get("steps", []) if isinstance(cfg, dict) else []:
                sf = step.get("state_file") if isinstance(step, dict) else None
                if isinstance(sf, str) and sf:
                    refs.append(f"{sub}/{sf}" if sub else sf)
        except Exception as e:  # noqa: BLE001
            refs.append(f"<unreadable:{type(e).__name__}>")
        out[key] = refs
    return out


def verify_binding(run_dir: Path, expected_files: Any) -> dict:
    """Re-hash the run directory and compare the COMPLETE set against the parent's manifest, before anything is loaded.
    Returns the discrepancy lists plus `actual` (the fresh manifest) and `state_files` (config -> state_file map)."""
    actual = artefact_manifest(run_dir)
    exp = expected_files if isinstance(expected_files, dict) else {}
    missing = sorted(set(exp) - set(actual))
    extra = sorted(set(actual) - set(exp))
    changed = sorted(k for k in set(exp) & set(actual) if exp[k] != actual[k])
    refs = processor_state_files(run_dir, actual)
    unresolved = sorted({f for files in refs.values() for f in files if f not in actual})
    missing_required = [k for k in REQUIRED_ARTEFACT_KEYS if k not in actual]
    ok = bool(exp) and not (missing or extra or changed or unresolved or missing_required)
    return {"ok": ok, "n_files": len(actual), "n_expected": len(exp), "missing": missing, "extra": extra, "changed": changed,
            "state_files_unresolved": unresolved, "missing_required": missing_required, "actual": actual, "state_files": refs}


def finish(report: dict, result, run_dir: Path, out_name: str, is_primary: bool) -> int:
    report["acceptance"] = result.as_dict()
    report["ok"] = bool(result.passed)
    (run_dir / out_name).write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if is_primary:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "offline_smolvla_latest.json").write_text(
            json.dumps({"run_id": report["run_id"], "run_dir": str(run_dir), "ok": report["ok"], "failures": result.failures, "generated_at": report["generated_at"]}, indent=2),
            encoding="utf-8",
        )
    summary = {k: report.get(k) for k in ("mode", "run_id", "ok", "device")}
    summary["failures"] = result.failures
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


def evaluate_only(primary_path: str, replay_path: str | None) -> int:
    """Acceptance path only (no torch). Exit 0 iff the primary report passes with the given replay report."""
    try:
        primary = json.loads(Path(primary_path).read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "failures": [f"primary_unreadable:{type(e).__name__}"]}))
        return 1
    replay = None
    if replay_path:
        try:
            replay = json.loads(Path(replay_path).read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            replay = {"unreadable": f"{type(e).__name__}"}
    result = evaluate_primary(primary, replay, CRITERIA)
    if primary.get("error") and "exception" not in result.failures:
        result.passed = False
        result.failures.append("exception")
    print(json.dumps({"ok": result.passed, "failures": result.failures, "n_checks": len(result.checks)}))
    return 0 if result.passed else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--replay", action="store_true", help="reload from --run-dir in this fresh process and compare")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--evaluate-only", nargs="+", metavar="REPORT_JSON", help="PRIMARY.json [REPLAY.json]: run only the acceptance evaluation")
    args = ap.parse_args()
    if args.evaluate_only:
        return evaluate_only(args.evaluate_only[0], args.evaluate_only[1] if len(args.evaluate_only) > 1 else None)

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.replay:
        if not args.run_dir or not args.run_id:
            print("--replay requires --run-dir and --run-id", file=sys.stderr)
            return 2
        run_id, run_dir = args.run_id, Path(args.run_dir)
    else:
        run_id = f"{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
        run_dir = RUNS / run_id
        run_dir.mkdir(parents=True, exist_ok=False)

    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": "replay" if args.replay else "primary",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "cwd": os.getcwd(),
        "interpreter": sys.executable,
        "device": device,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "hardware_connected": False,
        "scope": "software load/run/round-trip only; synthetic inputs; no robot semantics, no task result, no transfer claim",
        "ok": False,
    }
    try:
        if args.replay:
            run_replay(report, device, run_dir)
        else:
            run_primary(report, device, run_dir)
    except Exception:  # noqa: BLE001
        report["error"] = traceback.format_exc()

    if args.replay:
        expected, expected_sf = None, None
        mp = run_dir / "artifact_manifest.json"
        if mp.exists():
            try:
                _m = json.loads(mp.read_text(encoding="utf-8"))
                expected, expected_sf = _m.get("files"), _m.get("processor_state_files")
            except Exception:  # noqa: BLE001
                expected, expected_sf = None, None
        result = evaluate_replay(dict(report, ok=not report.get("error")), run_id, report.get("input_sha256"), CRITERIA, expected_artefacts=expected, expected_state_files=expected_sf)
        result.checks.pop("replay_ok_flag", None)
        result.failures = [k for k in result.failures if k != "replay_ok_flag"]
        result.passed = not result.failures and not report.get("error")
        return finish(report, result, run_dir, "replay_report.json", is_primary=False)
    replay_path = run_dir / "replay_report.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8")) if replay_path.exists() else None
    result = evaluate_primary(report, replay, CRITERIA)
    if report.get("error"):
        result.passed = False
        if "exception" not in result.failures:
            result.failures.append("exception")
    return finish(report, result, run_dir, "primary_report.json", is_primary=True)


def make_batch(torch, dim=6):
    g = torch.Generator().manual_seed(1234)
    batch = {
        "observation.state": torch.tensor([[1000.0, 3096.0, 2000.0, 3000.0, 2048.0, 2033.0][:dim]]),
        "observation.images.camera1": torch.rand(1, 3, 256, 256, generator=g),
        "observation.images.camera2": torch.rand(1, 3, 256, 256, generator=g),
        "observation.images.camera3": torch.rand(1, 3, 256, 256, generator=g),
        "task": ["pick up the cube and place it in the box"],
    }
    noise = torch.randn(1, 50, 32, generator=g)
    return batch, noise


def run_primary(report: dict, device: str, run_dir: Path) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_model

    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    t0 = time.perf_counter()
    path = snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=["*.json", "*.safetensors"])
    report["download"] = {
        "local_path": path, "revision_requested": REVISION, "seconds": round(time.perf_counter() - t0, 1), "files": sorted(os.listdir(path)),
        "model_safetensors_sha256": sha256_file(Path(path) / "model.safetensors"),
    }
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    report["config"] = {
        "input_features": {k: list(v.shape) for k, v in cfg.input_features.items()},
        "output_features": {k: list(v.shape) for k, v in cfg.output_features.items()},
        "max_state_dim": cfg.max_state_dim, "max_action_dim": cfg.max_action_dim, "chunk_size": cfg.chunk_size, "n_action_steps": cfg.n_action_steps,
        "normalization_mapping": {k: str(v) for k, v in cfg.normalization_mapping.items()}, "load_vlm_weights": cfg.load_vlm_weights, "vlm_model_name": cfg.vlm_model_name,
    }
    t0 = time.perf_counter()
    policy = SmolVLAPolicy.from_pretrained(path, config=cfg)
    report["load_seconds"] = round(time.perf_counter() - t0, 1)
    missing, unexpected = load_model(policy, os.path.join(path, "model.safetensors"), strict=False, device=device)
    dtypes: dict[str, int] = {}
    for p in policy.parameters():
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
    report["weights"] = {
        "missing_keys": sorted(missing), "unexpected_keys": sorted(unexpected), "n_missing": len(missing), "n_unexpected": len(unexpected),
        "total_params": int(sum(p.numel() for p in policy.parameters())),
        "requires_grad_params_in_eval_instance": int(sum(p.numel() for p in policy.parameters() if p.requires_grad)),
        "param_dtypes": dtypes,
        "note": "acceptance allow-list is empty: any missing or unexpected key fails the run (SUP-05 precondition)",
    }
    wrong_stats = {
        "observation.state": {"mean": torch.full((6,), 12345.0), "std": torch.full((6,), 1.0)},
        "action": {"mean": torch.full((6,), 12345.0), "std": torch.full((6,), 1.0)},
    }
    pre, post = make_pre_post_processors(cfg, pretrained_path=path, dataset_stats=wrong_stats, preprocessor_overrides={"device_processor": {"device": device}})
    norm_steps = [s for s in pre.steps if type(s).__name__ == "NormalizerProcessorStep"]
    unnorm_steps = [s for s in post.steps if type(s).__name__ == "UnnormalizerProcessorStep"]
    pre_keys = sorted((getattr(norm_steps[0], "_tensor_stats", {}) or {}).keys()) if norm_steps else []
    post_keys = sorted((getattr(unnorm_steps[0], "_tensor_stats", {}) or {}).keys()) if unnorm_steps else []
    zeros_out = post(torch.zeros(1, 2, 6)).flatten().tolist()
    report["sup04_pretrained_branch"] = {
        "preprocessor_steps": [type(s).__name__ for s in pre.steps], "postprocessor_steps": [type(s).__name__ for s in post.steps],
        "pretrained_normalizer_stat_keys": pre_keys, "pretrained_unnormalizer_stat_keys": post_keys,
        "pretrained_normalizer_feature_keys": sorted(getattr(norm_steps[0], "features", {}).keys()) if norm_steps else [],
        "observation_state_and_action_have_stats_in_pretrained_processor": ("observation.state" in pre_keys and "action" in post_keys),
        "wrong_stats_mean_passed": 12345.0, "dataset_stats_ignored_by_pretrained_branch": "observation.state" not in pre_keys,
        "unnormalize_of_zeros": zeros_out, "postprocessor_is_identity_for_action": all(v == 0.0 for v in zeros_out),
        "finding": "at this revision the published processors carry stats only under so100*.buffer.action keys; observation.state / action pass through unchanged. The key names do NOT establish the source data's full provenance or units.",
    }
    batch, noise = make_batch(torch)
    batch_file = run_dir / "offline_batch.pt"
    torch.save({"batch": batch, "noise": noise}, batch_file)
    report["input_sha256"] = sha256_file(batch_file)
    processed = pre(dict(batch))
    report["processed_keys"] = {k: (list(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in processed.items()}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        chunk = policy.predict_action_chunk(processed, noise=noise.to(device))
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    t1 = time.perf_counter()
    with torch.no_grad():
        chunk2 = policy.predict_action_chunk(processed, noise=noise.to(device))
    if device == "cuda":
        torch.cuda.synchronize()
    dt2 = time.perf_counter() - t1
    actions = post(chunk)
    report["inference"] = {
        "chunk_shape_normalized": list(chunk.shape), "actions_shape_unnormalized": list(actions.shape),
        "first_call_seconds": round(dt, 3), "second_call_seconds": round(dt2, 3),
        "repeat_same_noise_max_abs_diff": float((chunk - chunk2).abs().max()),
        "actions_min": float(actions.min()), "actions_max": float(actions.max()), "actions_first_step": actions[0, 0].flatten().tolist(),
        "finite": bool(torch.isfinite(actions).all()),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None,
        "note": "random images + arbitrary raw state; values carry no robot meaning; pretrained postprocessor is identity here",
    }
    torch.save({"chunk": chunk.cpu(), "actions": actions.cpu()}, run_dir / "offline_actions.pt")
    reload_dir = run_dir / "reload_test"
    reload_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(reload_dir)
    pre.save_pretrained(reload_dir)
    post.save_pretrained(reload_dir)
    report["saved_to"] = {"dir": str(reload_dir), "files": sorted(os.listdir(reload_dir))}
    target_processor_check(report, run_dir)
    # artefact manifest AFTER everything is written; the replay must hash the very same files
    man = artefact_manifest(run_dir)
    missing_req = [k for k in REQUIRED_ARTEFACT_KEYS if k not in man]
    refs = processor_state_files(run_dir, man)
    report["artifact_sha256"] = man
    report["artifact_manifest_missing_required"] = missing_req
    report["processor_state_files"] = refs
    report["processor_state_files_unresolved"] = sorted({f for files in refs.values() for f in files if f not in man})
    report["artifact_manifest_n_files"] = len(man)
    (run_dir / "artifact_manifest.json").write_text(
        json.dumps({"run_id": report["run_id"], "n_files": len(man), "files": man, "processor_state_files": refs}, indent=2), encoding="utf-8"
    )
    del policy
    if device == "cuda":
        torch.cuda.empty_cache()
    env = dict(os.environ, PYTHONUTF8="1")
    cmd = [sys.executable, __file__, "--replay", "--device", device, "--run-dir", str(run_dir), "--run-id", report["run_id"]]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=1800)
    report["replay_subprocess"] = {"cmd": cmd, "exit_code": r.returncode, "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:]}


def target_processor_check(report: dict, run_dir: Path) -> None:
    import numpy as np
    import torch

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    from lerobot.processor import PolicyProcessorPipeline, policy_action_to_transition, transition_to_policy_action

    from nexarm_transfer.contracts import MeanStd, dual_arm_feature_names

    names = dual_arm_feature_names()
    rng = np.random.default_rng(7)
    samples = rng.normal(np.linspace(500, 3500, 12), np.linspace(5, 400, 12), size=(4000, 12))
    ms = MeanStd.from_samples(samples, names)
    stats = {
        "observation.state": {"mean": torch.tensor(ms.mean, dtype=torch.float32), "std": torch.tensor(ms.std, dtype=torch.float32)},
        "action": {"mean": torch.tensor(ms.mean, dtype=torch.float32), "std": torch.tensor(ms.std, dtype=torch.float32)},
    }
    cfg12 = SmolVLAConfig(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(12,)),
            "observation.images.camera1": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.images.camera2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.images.camera3": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(12,))},
        device="cpu",
    )
    pre12, post12 = make_smolvla_pre_post_processors(cfg12, dataset_stats=stats)
    x = torch.tensor([[1000.0, 3096.0, 2000.0, 3000.0, 2048.0, 2033.0, 1100.0, 3000.0, 2100.0, 2900.0, 2000.0, 1500.0]])
    batch = {
        "observation.state": x.clone(),
        "observation.images.camera1": torch.zeros(1, 3, 256, 256), "observation.images.camera2": torch.zeros(1, 3, 256, 256), "observation.images.camera3": torch.zeros(1, 3, 256, 256),
        "action": x.clone(), "task": ["dual arm placeholder"],
    }
    out = pre12(dict(batch))
    z_state = out["observation.state"].flatten()
    z_ref = torch.tensor(ms.normalize(x.numpy()), dtype=torch.float32).flatten()
    back = post12(out["action"].clone())
    d = run_dir / "target12"
    d.mkdir(parents=True, exist_ok=True)
    pre12.save_pretrained(d)
    post12.save_pretrained(d)
    pre12b = PolicyProcessorPipeline.from_pretrained(d, config_filename="policy_preprocessor.json")
    post12b = PolicyProcessorPipeline.from_pretrained(d, config_filename="policy_postprocessor.json", to_transition=policy_action_to_transition, to_output=transition_to_policy_action)
    out_b = pre12b(dict(batch))
    back_b = post12b(out_b["action"].clone())
    torch.save({"batch": batch, "z_state": z_state.clone(), "x": x.clone()}, run_dir / "target12_batch.pt")
    report["target12_processor"] = {
        "state_dim": 12,
        "normalized_state_matches_project_meanstd_max_abs_diff": float((z_state - z_ref).abs().max()),
        "left_right_differ_after_normalization": bool(not torch.allclose(z_state[:6], z_state[6:])),
        "action_roundtrip_max_abs_diff": float((back.flatten() - x.flatten()).abs().max()),
        "reload_normalized_state_max_abs_diff": float((out_b["observation.state"].flatten() - z_state).abs().max()),
        "reload_roundtrip_max_abs_diff": float((back_b.flatten() - x.flatten()).abs().max()),
        "saved_to": str(d),
        "note": "SYNTHETIC statistics; real target statistics must come from the training split of real episodes (M3); independent-process reload reported by the replay subprocess.",
    }


def run_replay(report: dict, device: str, run_dir: Path) -> None:
    import torch

    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline, policy_action_to_transition, transition_to_policy_action

    reload_dir = run_dir / "reload_test"
    batch_file = run_dir / "offline_batch.pt"
    report["input_sha256"] = sha256_file(batch_file)
    # FR4-04: hash what this process is about to read and verify the COMPLETE set (keys + hashes + state_file closure)
    # against the parent's manifest BEFORE any config/model/statistics file is loaded. A discrepancy aborts the replay.
    mp = run_dir / "artifact_manifest.json"
    parent = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    binding = verify_binding(run_dir, parent.get("files"))
    report["artifact_sha256"] = binding.pop("actual")
    report["processor_state_files"] = binding.pop("state_files")
    report["artifact_binding"] = binding
    if not binding["ok"]:
        keys = ("missing", "extra", "changed", "state_files_unresolved", "missing_required", "n_files", "n_expected")
        raise RuntimeError("artefact binding failed before load: " + json.dumps({k: binding[k] for k in keys}))
    cfg = PreTrainedConfig.from_pretrained(reload_dir)
    cfg.device = device
    policy = SmolVLAPolicy.from_pretrained(reload_dir, config=cfg)
    pre = PolicyProcessorPipeline.from_pretrained(reload_dir, config_filename="policy_preprocessor.json", overrides={"device_processor": {"device": device}})
    post = PolicyProcessorPipeline.from_pretrained(reload_dir, config_filename="policy_postprocessor.json", to_transition=policy_action_to_transition, to_output=transition_to_policy_action)
    saved = torch.load(batch_file)
    ref = torch.load(run_dir / "offline_actions.pt")
    processed = pre(dict(saved["batch"]))
    with torch.no_grad():
        chunk = policy.predict_action_chunk(processed, noise=saved["noise"].to(device))
    actions = post(chunk)
    report["replay"] = {
        "chunk_max_abs_diff_vs_primary": float((chunk.cpu() - ref["chunk"]).abs().max()),
        "actions_max_abs_diff_vs_primary": float((actions.cpu() - ref["actions"]).abs().max()),
        "shape": list(actions.shape), "process": "fresh python process", "pid": os.getpid(),
    }
    d = run_dir / "target12"
    t = torch.load(run_dir / "target12_batch.pt")
    pre12 = PolicyProcessorPipeline.from_pretrained(d, config_filename="policy_preprocessor.json")
    post12 = PolicyProcessorPipeline.from_pretrained(d, config_filename="policy_postprocessor.json", to_transition=policy_action_to_transition, to_output=transition_to_policy_action)
    out = pre12(dict(t["batch"]))
    back = post12(out["action"].clone())
    report["target12_reload"] = {
        "normalized_state_max_abs_diff": float((out["observation.state"].flatten() - t["z_state"]).abs().max()),
        "roundtrip_max_abs_diff": float((back.flatten() - t["x"].flatten()).abs().max()),
        "process": "fresh python process",
    }


if __name__ == "__main__":
    sys.exit(main())
