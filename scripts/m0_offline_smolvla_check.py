"""M0 offline SmolVLA sample check (real model, synthetic batch, no robot, no cameras).

What it does
  1. snapshot_download lerobot/smolvla_base at the pinned revision (json + safetensors only)
  2. SmolVLAPolicy.from_pretrained -> record missing / unexpected keys explicitly (strict=False in lerobot!)
  3. make_pre_post_processors(pretrained_path=...) with a DELIBERATELY WRONG dataset_stats
     -> shows the pretrained branch ignores dataset_stats (SUP-04 behavioural reproduction)
  4. one synthetic batch (3 cameras, 6-dim raw state, task string) -> preprocessor -> predict_action_chunk
     with a fixed noise tensor -> postprocessor ; records shape / time / VRAM
  5. save policy + processors to outputs/m0/reload_test, then re-run this script with --replay in a
     fresh process to reload and compare the action chunk on the identical batch + noise
  6. target-processor path: SmolVLAConfig with 12-dim state/action, make_smolvla_pre_post_processors
     with asymmetric 12-dim stats -> normalize/unnormalize round trip, save/reload equality

What it does NOT show: anything about NexArm semantics, task success or transfer. It only proves
the pinned software stack can load, run and round-trip the model on this machine.

Run:  set PYTHONUTF8=1 && .venv\\Scripts\\python.exe scripts\\m0_offline_smolvla_check.py [--device cuda|cpu]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "m0"
OUT.mkdir(parents=True, exist_ok=True)
RELOAD_DIR = OUT / "reload_test"
MODEL_ID = "lerobot/smolvla_base"
REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
BATCH_FILE = OUT / "offline_batch.pt"
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--replay", action="store_true", help="reload from outputs/m0/reload_test and compare")
    args = ap.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": "replay" if args.replay else "primary",
        "device": device,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "hardware_connected": False,
        "scope": "software load/run/round-trip only; no robot semantics, no task result, no transfer claim",
    }
    try:
        if args.replay:
            run_replay(report, device)
        else:
            run_primary(report, device)
        report["ok"] = True
    except Exception:  # noqa: BLE001
        report["ok"] = False
        report["error"] = traceback.format_exc()
    name = "offline_smolvla_replay_report.json" if args.replay else "offline_smolvla_report.json"
    (OUT / name).write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str)[:6000])
    return 0 if report["ok"] else 1


def make_batch(torch, device, dim=6):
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


def run_primary(report: dict, device: str) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_model

    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    t0 = time.perf_counter()
    path = snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=["*.json", "*.safetensors"])
    report["download"] = {"local_path": path, "seconds": round(time.perf_counter() - t0, 1), "files": sorted(os.listdir(path))}

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    report["config"] = {
        "input_features": {k: list(v.shape) for k, v in cfg.input_features.items()},
        "output_features": {k: list(v.shape) for k, v in cfg.output_features.items()},
        "max_state_dim": cfg.max_state_dim,
        "max_action_dim": cfg.max_action_dim,
        "chunk_size": cfg.chunk_size,
        "n_action_steps": cfg.n_action_steps,
        "normalization_mapping": {k: str(v) for k, v in cfg.normalization_mapping.items()},
        "load_vlm_weights": cfg.load_vlm_weights,
        "vlm_model_name": cfg.vlm_model_name,
    }

    t0 = time.perf_counter()
    policy = SmolVLAPolicy.from_pretrained(path, config=cfg)
    report["load_seconds"] = round(time.perf_counter() - t0, 1)
    # explicit key audit (lerobot loads with strict=False and only logs)
    missing, unexpected = load_model(policy, os.path.join(path, "model.safetensors"), strict=False, device=device)
    n_params = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    dtypes = {}
    for p in policy.parameters():
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
    report["weights"] = {
        "missing_keys": sorted(missing),
        "unexpected_keys": sorted(unexpected),
        "n_missing": len(missing),
        "n_unexpected": len(unexpected),
        "total_params": n_params,
        "requires_grad_params_in_eval_instance": n_train,
        "param_dtypes": dtypes,
        "note": "missing keys of the checkpoint vs. module; non-empty lists must be explained before any pretrained claim (SUP-05)",
    }

    # --- SUP-04 behavioural: pretrained processor branch ignores dataset_stats
    wrong_stats = {
        "observation.state": {"mean": torch.full((6,), 12345.0), "std": torch.full((6,), 1.0)},
        "action": {"mean": torch.full((6,), 12345.0), "std": torch.full((6,), 1.0)},
    }
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=path,
        dataset_stats=wrong_stats,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    norm_steps = [s for s in pre.steps if type(s).__name__ == "NormalizerProcessorStep"]
    unnorm_steps = [s for s in post.steps if type(s).__name__ == "UnnormalizerProcessorStep"]

    def _stats(step, key):
        ts = getattr(step, "_tensor_stats", {}) or {}
        if key not in ts:
            return None
        return {k: torch.as_tensor(v).flatten().float().cpu().tolist() for k, v in ts[key].items()}

    loaded_state = _stats(norm_steps[0], "observation.state") if norm_steps else None
    loaded_action = _stats(unnorm_steps[0], "action") if unnorm_steps else None
    loaded_mean = loaded_state["mean"] if loaded_state else None
    pre_keys = sorted((getattr(norm_steps[0], "_tensor_stats", {}) or {}).keys()) if norm_steps else []
    post_keys = sorted((getattr(unnorm_steps[0], "_tensor_stats", {}) or {}).keys()) if unnorm_steps else []
    zeros_out = post(torch.zeros(1, 2, 6)).flatten().tolist()
    report["sup04_pretrained_branch"] = {
        "preprocessor_steps": [type(s).__name__ for s in pre.steps],
        "postprocessor_steps": [type(s).__name__ for s in post.steps],
        "pretrained_normalizer_stat_keys": pre_keys,
        "pretrained_unnormalizer_stat_keys": post_keys,
        "pretrained_normalizer_feature_keys": sorted(getattr(norm_steps[0], "features", {}).keys()) if norm_steps else [],
        "observation_state_and_action_have_stats_in_pretrained_processor": ("observation.state" in pre_keys and "action" in post_keys),
        "unnormalize_of_zeros": zeros_out,
        "postprocessor_is_identity_for_action": all(v == 0.0 for v in zeros_out),
        "finding": "at this revision the published processors carry stats only under so100*.buffer.action keys; observation.state / action are passed through unchanged, so the 'unnormalized' actions below are still in the model's normalized space",
        "pretrained_state_stats_loaded_from_safetensors": loaded_state,
        "pretrained_action_stats_loaded_from_safetensors": loaded_action,
        "stats_scale_note": "these are the SOURCE training-set statistics of smolvla_base; their unit/semantics are not NexArm raw 0..4095 and must not be reused for the target (SUP-03/04)",
        "state_mean_in_loaded_normalizer": loaded_mean,
        "wrong_stats_mean_passed": 12345.0,
        "dataset_stats_ignored_by_pretrained_branch": ("observation.state" not in pre_keys) or (loaded_mean is not None and all(abs(m - 12345.0) > 1 for m in loaded_mean)),
        "conclusion": "when pretrained_path is given, dataset_stats is NOT applied; target stats must be injected via a rebuilt processor or overrides",
    }

    # --- one synthetic batch through the real pipeline
    batch, noise = make_batch(torch, device)
    torch.save({"batch": batch, "noise": noise}, BATCH_FILE)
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
        "chunk_shape_normalized": list(chunk.shape),
        "actions_shape_unnormalized": list(actions.shape),
        "first_call_seconds": round(dt, 3),
        "second_call_seconds": round(dt2, 3),
        "repeat_same_noise_max_abs_diff": float((chunk - chunk2).abs().max()),
        "actions_min": float(actions.min()),
        "actions_max": float(actions.max()),
        "actions_first_step": actions[0, 0].flatten().tolist(),
        "finite": bool(torch.isfinite(actions).all()),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None,
        "note": "random images + arbitrary raw state; values carry no robot meaning, only shape/finite/timing",
    }
    torch.save({"chunk": chunk.cpu(), "actions": actions.cpu()}, OUT / "offline_actions.pt")

    # --- save / reload in a fresh process
    RELOAD_DIR.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(RELOAD_DIR)
    pre.save_pretrained(RELOAD_DIR)
    post.save_pretrained(RELOAD_DIR)
    report["saved_to"] = {"dir": str(RELOAD_DIR), "files": sorted(os.listdir(RELOAD_DIR))}
    del policy
    if device == "cuda":
        torch.cuda.empty_cache()
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run([sys.executable, __file__, "--replay", "--device", device], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=1800)
    report["replay_subprocess"] = {"exit_code": r.returncode, "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:]}
    rp = OUT / "offline_smolvla_replay_report.json"
    if rp.exists():
        report["replay_result"] = json.loads(rp.read_text(encoding="utf-8")).get("replay")

    # --- target processor path (12-dim) with lerobot pieces
    target_processor_check(report, device)


def target_processor_check(report: dict, device: str) -> None:
    import numpy as np
    import torch

    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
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
        "observation.images.camera1": torch.zeros(1, 3, 256, 256),
        "observation.images.camera2": torch.zeros(1, 3, 256, 256),
        "observation.images.camera3": torch.zeros(1, 3, 256, 256),
        "action": x.clone(),
        "task": ["dual arm placeholder"],
    }
    out = pre12(dict(batch))
    z_state = out["observation.state"].flatten()
    z_ref = torch.tensor(ms.normalize(x.numpy()), dtype=torch.float32).flatten()
    back = post12(out["action"].clone())
    d = RELOAD_DIR / "target12"
    d.mkdir(parents=True, exist_ok=True)
    pre12.save_pretrained(d)
    post12.save_pretrained(d)
    pre12b = PolicyProcessorPipeline.from_pretrained(d, config_filename="policy_preprocessor.json")
    post12b = PolicyProcessorPipeline.from_pretrained(
        d, config_filename="policy_postprocessor.json", to_transition=policy_action_to_transition, to_output=transition_to_policy_action
    )
    out_b = pre12b(dict(batch))
    back_b = post12b(out_b["action"].clone())
    report["target12_processor"] = {
        "state_dim": 12,
        "normalized_state_matches_project_meanstd_max_abs_diff": float((z_state - z_ref).abs().max()),
        "left_right_differ_after_normalization": bool(not torch.allclose(z_state[:6], z_state[6:])),
        "action_roundtrip_max_abs_diff": float((back.flatten() - x.flatten()).abs().max()),
        "reload_normalized_state_max_abs_diff": float((out_b["observation.state"].flatten() - z_state).abs().max()),
        "reload_roundtrip_max_abs_diff": float((back_b.flatten() - x.flatten()).abs().max()),
        "saved_to": str(d),
        "note": "synthetic stats; real target stats must come from the training split of real episodes (M3)",
    }


def run_replay(report: dict, device: str) -> None:
    import torch

    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline, policy_action_to_transition, transition_to_policy_action

    cfg = PreTrainedConfig.from_pretrained(RELOAD_DIR)
    cfg.device = device
    policy = SmolVLAPolicy.from_pretrained(RELOAD_DIR, config=cfg)
    pre = PolicyProcessorPipeline.from_pretrained(RELOAD_DIR, config_filename="policy_preprocessor.json", overrides={"device_processor": {"device": device}})
    post = PolicyProcessorPipeline.from_pretrained(
        RELOAD_DIR, config_filename="policy_postprocessor.json", to_transition=policy_action_to_transition, to_output=transition_to_policy_action
    )
    saved = torch.load(BATCH_FILE)
    ref = torch.load(OUT / "offline_actions.pt")
    processed = pre(dict(saved["batch"]))
    with torch.no_grad():
        chunk = policy.predict_action_chunk(processed, noise=saved["noise"].to(device))
    actions = post(chunk)
    report["replay"] = {
        "chunk_max_abs_diff_vs_primary": float((chunk.cpu() - ref["chunk"]).abs().max()),
        "actions_max_abs_diff_vs_primary": float((actions.cpu() - ref["actions"]).abs().max()),
        "shape": list(actions.shape),
        "process": "fresh python process",
    }


if __name__ == "__main__":
    sys.exit(main())
