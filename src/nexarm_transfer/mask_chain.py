"""Training-input chain check for `action_is_pad` (M3, round 28; supervisor round 27 / codex_to_claude_027 next scope).

Follows the LOCKED vendored training entry step by step on a verified synthetic rehearsal dataset and records, for running
inputs (not source text), whether the padding mask is present, boolean, correctly shaped, equal to the segment-derived
expectation and actually used by the loss:

  A. dataset + DataLoader + collate  : LeRobotDataset with delta_timestamps from resolve_delta_timestamps(policy config, meta)
                                       (exactly how lerobot_train builds them), the collate the train script would select
                                       (lerobot_collate_fn only when the dataset has language columns, else torch default),
                                       batch["action_is_pad"] bool (B, chunk) == per-item expectation from segments.json,
                                       batch["action"] (B, chunk, n) == the clamped source rows of the same segment
  B. processor                        : make_pre_post_processors(policy config, dataset_stats=meta.stats) (the train path when no
                                       pretrained processor is given); the mask key must survive unchanged (same tensor values,
                                       dtype, shape), actions/state normalised, language tokens added, no spurious batch dim
  C. training entry (loss)            : SmolVLAPolicy from the cached locked checkpoint with a 12-dim config on CPU, fixed
                                       noise/time, eval mode, no optimizer and no parameter update. The forward's scalar loss is
                                       DECOMPOSED: the same per-element losses are recomputed with policy.model.forward and the
                                       masked reduction (sum over ~pad / (valid steps x action dim)) must equal the forward's loss;
                                       the unmasked mean must differ whenever any position is padded; losses_after_in_ep_bound must
                                       equal the mean of the masked per-element losses; reduction="none" must equal the per-sample
                                       formula; a batch WITHOUT the key must fall back to the unmasked mean (negative control);
                                       an all-padded mask must give loss 0. Sensitivity controls: corrupting a VALID action
                                       changes the loss; corrupting PADDED actions must leave the masked reduction equal to the
                                       forward loss; its measured effect on valid positions is reported, not assumed.

Not claimed: training success, convergence, task ability, real data, real cameras or robots; the action vectors are synthetic.
No GPU, no download (HF_HUB_OFFLINE), no hardware.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[2]
VENDOR_SRC = REPO_ROOT / "vendor" / "lerobot-nexarm" / "src"
MODEL_ID = "lerobot/smolvla_base"
MODEL_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
STATE_DIM = 12


def _ensure_vendor():
    try:
        import lerobot  # noqa: F401
    except Exception:  # noqa: BLE001
        if VENDOR_SRC.exists():
            sys.path.insert(0, str(VENDOR_SRC))


def _tensor_summary(t: Any) -> Any:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return type(t).__name__
    if isinstance(t, torch.Tensor):
        return {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}
    if isinstance(t, (list, tuple)):
        return {"type": type(t).__name__, "len": len(t)}
    return type(t).__name__


# ---------------------------------------------------------------------------- helpers (unit-testable)
def chw_from_feature(feature: dict) -> tuple[int, int, int]:
    """FR28-02: map a dataset image feature to the (C, H, W) PolicyFeature shape EXPLICITLY by axis name. LeRobot v3 image
    features declare shape [H, W, C] with names [height, width, channels]; a plain reversal would give (C, W, H) and mislabel
    every non-square image. Falls back to position (H, W, C) when names are absent; refuses anything that is not 3-D."""
    shape = [int(x) for x in feature.get("shape", [])]
    if len(shape) != 3:
        raise ValueError(f"image feature shape must be 3-D, got {shape}")
    names = feature.get("names")
    if isinstance(names, (list, tuple)) and len(names) == 3 and {str(n) for n in names} == {"height", "width", "channels"}:
        by = {str(n): shape[i] for i, n in enumerate(names)}
        return by["channels"], by["height"], by["width"]
    if shape[0] in (1, 3, 4) and shape[2] not in (1, 3, 4):
        return shape[0], shape[1], shape[2]          # already (C, H, W)
    return shape[2], shape[0], shape[1]              # (H, W, C) by position


class CallCounter:
    """Counts calls to a bound method by wrapping it (FR28-01: forward counts come from real counters, not from len(variants))."""

    def __init__(self, owner: Any, name: str):
        self.owner, self.name, self.calls = owner, name, 0
        self._orig = getattr(owner, name)

        def wrapped(*a, **k):
            self.calls += 1
            return self._orig(*a, **k)

        setattr(owner, name, wrapped)

    def restore(self) -> None:
        setattr(self.owner, self.name, self._orig)


def dtype_histogram(module: Any) -> dict[str, Any]:
    """Tensor count and element count per dtype over a module's state_dict (FR28-01: the loaded weights are NOT all FP32)."""
    counts: dict[str, int] = {}
    numel: dict[str, int] = {}
    for t in module.state_dict().values():
        k = str(t.dtype).replace("torch.", "")
        counts[k] = counts.get(k, 0) + 1
        numel[k] = numel.get(k, 0) + int(t.numel())
    return {"tensors_by_dtype": counts, "numel_by_dtype": numel}


# ---------------------------------------------------------------------------- pure checks (unit-testable on real or mutated batches)
def expected_masks(indices: list[int], segments: list[dict], chunk: int) -> list[list[bool]]:
    seg_for = {}
    for s in segments:
        for g in range(int(s["row_from"]), int(s["row_to"])):
            seg_for[g] = s
    out = []
    for g in indices:
        s = seg_for[int(g)]
        out.append([(int(g) + j >= int(s["row_to"])) for j in range(chunk)])
    return out


def check_loader_batch(batch: Any, chunk: int, n_action: int, exp_masks: list[list[bool]], exp_actions: list[list[list[float]]]) -> list[str]:
    import torch

    problems: list[str] = []
    if not isinstance(batch, dict):
        return ["batch_not_a_dict"]
    if "action_is_pad" not in batch:
        problems.append("action_is_pad_missing_from_batch")
    else:
        m = batch["action_is_pad"]
        if not isinstance(m, torch.Tensor):
            problems.append(f"action_is_pad_not_a_tensor:{type(m).__name__}")
        else:
            if m.dtype != torch.bool:
                problems.append(f"action_is_pad_dtype:{m.dtype}")
            if tuple(m.shape) != (len(exp_masks), chunk):
                problems.append(f"action_is_pad_shape:{tuple(m.shape)}!={(len(exp_masks), chunk)}")
            elif m.tolist() != exp_masks:
                problems.append("action_is_pad_values_differ_from_segment_expectation")
    a = batch.get("action")
    if not isinstance(a, torch.Tensor) or tuple(a.shape) != (len(exp_masks), chunk, n_action):
        problems.append(f"action_chunk_shape:{None if not isinstance(a, torch.Tensor) else tuple(a.shape)}")
    else:
        exp = torch.tensor(exp_actions, dtype=a.dtype)
        if not torch.equal(a, exp):
            problems.append("action_values_differ_from_clamped_segment_rows")
    if not isinstance(batch.get("task"), list) or not all(isinstance(s, str) and s for s in batch["task"]):
        problems.append("task_not_a_list_of_strings")
    return problems


def check_processed_batch(raw: Any, proc: Any, stats: dict, n_action: int) -> list[str]:
    import torch

    problems: list[str] = []
    if "action_is_pad" not in proc:
        return ["action_is_pad_dropped_by_processor"]
    m0, m1 = raw["action_is_pad"], proc["action_is_pad"]
    if not isinstance(m1, torch.Tensor) or m1.dtype != torch.bool:
        problems.append(f"action_is_pad_type_changed:{type(m1).__name__}/{getattr(m1, 'dtype', None)}")
    elif tuple(m1.shape) != tuple(m0.shape) or not torch.equal(m1.cpu(), m0.cpu()):
        problems.append("action_is_pad_values_or_shape_changed_by_processor")
    a0, a1 = raw["action"], proc["action"]
    if tuple(a1.shape) != tuple(a0.shape):
        problems.append(f"action_shape_changed:{tuple(a1.shape)}")
    else:
        mean = torch.as_tensor(np.asarray(stats["action"]["mean"], dtype=np.float32)).reshape(1, 1, -1)
        std = torch.as_tensor(np.asarray(stats["action"]["std"], dtype=np.float32)).reshape(1, 1, -1)
        if not torch.allclose(a1.cpu(), (a0 - mean) / std, atol=1e-4, rtol=1e-4):
            problems.append("action_not_normalised_with_dataset_stats")
    s0, s1 = raw["observation.state"], proc["observation.state"]
    mean_s = torch.as_tensor(np.asarray(stats["observation.state"]["mean"], dtype=np.float32)).reshape(1, -1)
    std_s = torch.as_tensor(np.asarray(stats["observation.state"]["std"], dtype=np.float32)).reshape(1, -1)
    if tuple(s1.shape) != tuple(s0.shape) or not torch.allclose(s1.cpu(), (s0 - mean_s) / std_s, atol=1e-4, rtol=1e-4):
        problems.append("state_not_normalised_with_dataset_stats")
    for key in ("observation.language.tokens", "observation.language.attention_mask"):
        if key not in proc or not isinstance(proc[key], torch.Tensor) or proc[key].shape[0] != m0.shape[0]:
            problems.append(f"{key}_missing_or_wrong_batch_size")
    return problems


# ---------------------------------------------------------------------------- the chain
def mask_chain_check(root: str | Path, chunk: int = 10, batch_size: int = 2, max_batches: int = 3, run_model: bool = True, device: str = "cpu") -> dict[str, Any]:
    _ensure_vendor()
    import torch

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.utils.collate import lerobot_collate_fn

    from .bundle_recorder import SEGMENTS_REL_PATH

    import lerobot

    root = Path(root)
    rep: dict[str, Any] = {"root": str(root), "chunk": chunk, "batch_size": batch_size, "device": device, "checks": {}, "metrics": {}, "problems": {}, "stages": {},
                           "environment": {"python": platform.python_version(), "torch": torch.__version__, "lerobot_path": str(Path(lerobot.__file__).resolve()), "lerobot_version": getattr(lerobot, "__version__", None),
                                           "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "threads": torch.get_num_threads()},
                           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    checks, metrics, problems, stages = rep["checks"], rep["metrics"], rep["problems"], rep["stages"]
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    reh = info.get("nexarm_rehearsal") or {}
    cams = list((reh.get("camera_role_to_feature") or {}).values())
    segs = json.loads((root / SEGMENTS_REL_PATH).read_text(encoding="utf-8"))["segments"]
    n_action = len(info["features"]["action"]["names"])
    # ---- policy config: the 12-dim target with this dataset's camera keys (shapes do not matter to SmolVLA: images are resized)
    cfg = SmolVLAConfig(input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)), **{k: PolicyFeature(type=FeatureType.VISUAL, shape=chw_from_feature(info["features"][k])) for k in cams}},
                        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(n_action,))}, device=device, chunk_size=chunk, n_action_steps=chunk)
    stages["config"] = {"input_features": {k: list(v.shape) for k, v in cfg.input_features.items()}, "output_features": {k: list(v.shape) for k, v in cfg.output_features.items()}, "chunk_size": cfg.chunk_size, "device": device,
                        "visual_shape_rule": "dataset image feature [H, W, C] (names height/width/channels) -> PolicyFeature (C, H, W) by axis name (FR28-02)"}
    # ---- stage A: dataset / DataLoader / collate exactly as the train script
    t0 = time.perf_counter()
    ds = LeRobotDataset("local/nexarm_synthetic_rehearsal", root=root, download_videos=False)
    delta = resolve_delta_timestamps(cfg, ds.meta)
    ds = LeRobotDataset("local/nexarm_synthetic_rehearsal", root=root, delta_timestamps=delta, download_videos=False)
    has_lang = bool(getattr(ds.meta, "has_language_columns", False))
    collate_fn = lerobot_collate_fn if has_lang else None
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    stages["A_loader"] = {"delta_timestamps": delta, "collate": "lerobot_collate_fn" if has_lang else "torch.default_collate (train script choice: dataset has no language columns)", "num_frames": len(ds), "num_episodes": ds.meta.total_episodes}
    data_actions: dict[int, list[float]] = {}
    for i in range(len(ds.hf_dataset)):
        row = ds.hf_dataset[i]
        data_actions[int(row["index"].item())] = [float(x) for x in row["action"].tolist()]
    seg_for: dict[int, dict] = {}
    for s in segs:
        for g in range(int(s["row_from"]), int(s["row_to"])):
            seg_for[g] = s
    a_problems: list[str] = []
    batches: list[dict] = []
    n_items = 0
    pad_positions = 0
    for bi, batch in enumerate(dl):
        if bi >= max_batches:
            break
        idx = [int(x) for x in batch["index"].tolist()]
        exp_m = expected_masks(idx, segs, chunk)
        exp_a = [[data_actions[max(int(seg_for[g]["row_from"]), min(int(seg_for[g]["row_to"]) - 1, g + j))] for j in range(chunk)] for g in idx]
        probs = check_loader_batch(batch, chunk, n_action, exp_m, exp_a)
        a_problems += [f"batch{bi}:{p}" for p in probs]
        # the alternative collate must give identical tensors (the selection must not change the mask)
        alt = (lerobot_collate_fn if collate_fn is None else torch.utils.data._utils.collate.default_collate)([ds[i] for i in range(bi * batch_size, min(len(ds), (bi + 1) * batch_size))])
        if not torch.equal(alt["action_is_pad"], batch["action_is_pad"]) or not torch.equal(alt["action"], batch["action"]):
            a_problems.append(f"batch{bi}:collate_variants_disagree")
        batches.append(batch)
        n_items += len(idx)
        pad_positions += int(batch["action_is_pad"].sum().item())
        for k in cams:
            if tuple(int(x) for x in batch[k].shape[-3:]) != tuple(cfg.input_features[k].shape):
                a_problems.append(f"batch{bi}:{k}:visual_feature_shape_{list(cfg.input_features[k].shape)}_differs_from_tensor_tail_{list(batch[k].shape[-3:])}")
        if bi == 0:
            stages["A_loader"]["first_batch"] = {"keys": {k: _tensor_summary(v) for k, v in batch.items()}, "action_is_pad": batch["action_is_pad"].tolist(), "index": idx, "episode_index": batch["episode_index"].tolist()}
    checks["A_mask_present_bool_shaped_and_segment_consistent"] = not a_problems and n_items > 0
    checks["A_padding_exercised"] = pad_positions > 0
    metrics["A"] = {"batches": len(batches), "items": n_items, "padded_positions": pad_positions, "seconds": round(time.perf_counter() - t0, 3)}
    if a_problems:
        problems["A"] = a_problems[:10]
    # ---- stage B: processors as the train script builds them when no pretrained processor path is given
    t1 = time.perf_counter()
    pre, post = make_pre_post_processors(cfg, dataset_stats=ds.meta.stats)
    stages["B_processor"] = {"steps": [type(s).__name__ for s in pre.steps], "dataset_stats_keys": sorted(ds.meta.stats.keys()) if ds.meta.stats else None}
    b_problems: list[str] = []
    processed: list[dict] = []
    for bi, batch in enumerate(batches):
        proc = pre(dict(batch))
        b_problems += [f"batch{bi}:{p}" for p in check_processed_batch(batch, proc, ds.meta.stats, n_action)]
        processed.append(proc)
        if bi == 0:
            stages["B_processor"]["first_batch_keys"] = {k: _tensor_summary(v) for k, v in proc.items()}
    checks["B_mask_survives_processor_unchanged"] = not b_problems and len(processed) > 0
    metrics["B"] = {"seconds": round(time.perf_counter() - t1, 3)}
    if b_problems:
        problems["B"] = b_problems[:10]
    if not run_model:
        rep["passed"] = all(checks.values())
        return rep
    # ---- stage C: the training entry (policy.forward) on CPU with fixed noise/time, loss decomposition
    from huggingface_hub import snapshot_download
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    t2 = time.perf_counter()
    path = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=["*.json", "*.safetensors"], local_files_only=True)
    policy = SmolVLAPolicy.from_pretrained(path, config=cfg)
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    rep["environment"]["model_path"] = path
    rep["environment"]["model_params"] = int(sum(p.numel() for p in policy.parameters()))
    rep["environment"]["model_dtypes"] = dtype_histogram(policy)                       # FR28-01: native weight dtypes (FP32 + BF16 mix at this checkpoint), not "pure FP32"
    rep["environment"]["loss_reduction_dtype"] = "float32 (per-element losses are returned as float32; GPU / autocast / gradients untested)"
    metrics["C_model_load_seconds"] = round(time.perf_counter() - t2, 1)
    cnt_policy = CallCounter(policy, "forward")
    cnt_core = CallCounter(policy.model, "forward")
    c_problems: list[str] = []
    variants: list[dict] = []
    batch = processed[0]
    bsz = batch["action"].shape[0]
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(bsz, chunk, cfg.max_action_dim, generator=g)
    tm = torch.rand(bsz, generator=g) * 0.9 + 0.05

    def forward(b: dict, reduction: str = "mean"):
        with torch.no_grad():
            return policy.forward(dict(b), noise=noise.clone(), time=tm.clone(), reduction=reduction)

    def per_element_losses(b: dict):
        with torch.no_grad():
            images, img_masks = policy.prepare_images(dict(b))
            state = policy.prepare_state(dict(b))
            actions = policy.prepare_action(dict(b))
            losses = policy.model.forward(images, img_masks, b["observation.language.tokens"], b["observation.language.attention_mask"], state, actions, noise.clone(), tm.clone())
            return losses[:, :, :n_action]

    t3 = time.perf_counter()
    loss0, ld0 = forward(batch)
    pad = batch["action_is_pad"]
    el = per_element_losses(batch)
    valid = (~pad).unsqueeze(-1).to(el.dtype)
    manual_masked = (el * valid).sum() / ((~pad).sum() * el.shape[-1]).clamp_min(1)
    manual_unmasked = el.mean()
    manual_in_ep_bound = (el * valid).mean()
    variants.append({"name": "baseline_with_mask", "loss": float(loss0), "loss_dict": {k: float(v) for k, v in ld0.items()}, "manual_masked": float(manual_masked), "manual_unmasked_mean": float(manual_unmasked),
                     "padded_positions": int(pad.sum().item()), "valid_positions": int((~pad).sum().item()), "seconds": round(time.perf_counter() - t3, 2)})
    if not torch.allclose(loss0, manual_masked, rtol=1e-5, atol=1e-6):
        c_problems.append(f"forward_loss!=masked_reduction:{float(loss0)}vs{float(manual_masked)}")
    if "losses_after_in_ep_bound" not in ld0 or abs(ld0["losses_after_in_ep_bound"] - float(manual_in_ep_bound)) > 1e-5:
        c_problems.append("losses_after_in_ep_bound_not_the_masked_mean")
    if pad.any() and torch.allclose(loss0, manual_unmasked, rtol=1e-6, atol=1e-7):
        c_problems.append("masked_loss_equals_unmasked_mean_despite_padding")
    # per-sample reduction
    per_sample, ld_ps = forward(batch, reduction="none")
    num_valid = ((~pad).sum(dim=1) * el.shape[-1]).clamp_min(1)
    manual_ps = (el * valid).sum(dim=(1, 2)) / num_valid
    if tuple(per_sample.shape) != (bsz,) or not torch.allclose(per_sample, manual_ps, rtol=1e-5, atol=1e-6):
        c_problems.append("reduction_none_not_per_sample_masked_formula")
    variants.append({"name": "reduction_none", "per_sample": [float(x) for x in per_sample.tolist()], "manual_per_sample": [float(x) for x in manual_ps.tolist()]})
    # negative control: mask removed -> the loss falls back to the unmasked mean and the in_ep_bound entry disappears
    b_nomask = {k: v for k, v in batch.items() if k != "action_is_pad"}
    loss_nm, ld_nm = forward(b_nomask)
    variants.append({"name": "mask_removed_negative_control", "loss": float(loss_nm), "loss_dict": {k: float(v) for k, v in ld_nm.items()}})
    if not torch.allclose(loss_nm, manual_unmasked, rtol=1e-5, atol=1e-6) or "losses_after_in_ep_bound" in ld_nm:
        c_problems.append("mask_removed_control_unexpected")
    if pad.any() and torch.allclose(loss_nm, loss0, rtol=1e-6, atol=1e-7):
        c_problems.append("loss_with_and_without_mask_identical_despite_padding")
    # all padded -> loss 0 (nothing counted)
    b_all = dict(batch, action_is_pad=torch.ones_like(pad))
    loss_all, _ = forward(b_all)
    variants.append({"name": "all_padded", "loss": float(loss_all)})
    if float(loss_all) != 0.0:
        c_problems.append(f"all_padded_loss_not_zero:{float(loss_all)}")
    # sensitivity controls
    a_valid = batch["action"].clone()
    first_valid = (~pad[0]).nonzero()[0].item()
    a_valid[0, first_valid, 0] += 5.0
    loss_v, _ = forward(dict(batch, action=a_valid))
    variants.append({"name": "corrupt_one_valid_action", "loss": float(loss_v), "delta_vs_baseline": float(loss_v - loss0)})
    if torch.allclose(loss_v, loss0, rtol=1e-6, atol=1e-7):
        c_problems.append("corrupting_a_valid_action_did_not_change_the_loss")
    if pad.any():
        a_pad = batch["action"].clone()
        a_pad[pad] = a_pad[pad] + 1000.0
        loss_p, _ = forward(dict(batch, action=a_pad))
        el_p = per_element_losses(dict(batch, action=a_pad))
        variants.append({"name": "corrupt_padded_actions", "loss": float(loss_p), "delta_vs_baseline": float(loss_p - loss0),
                         "note": "padded actions enter the action expert as (noisy) inputs; whether they influence valid positions is MEASURED here as delta_vs_baseline (0.0 means no influence in this forward); their own loss terms are excluded by the mask (padded-position losses below are large but do not reach the scalar loss)",
                         "mean_loss_at_padded_positions": float(el_p[pad].mean()), "mean_loss_at_valid_positions": float(el_p[~pad].mean()),
                         "manual_masked_recomputed": float((el_p * valid).sum() / ((~pad).sum() * el_p.shape[-1]).clamp_min(1))})
        if not torch.allclose(loss_p, (el_p * valid).sum() / ((~pad).sum() * el_p.shape[-1]).clamp_min(1), rtol=1e-5, atol=1e-6):
            c_problems.append("corrupt_padded_variant_loss_not_the_masked_reduction")
    stages["C_training_entry"] = {"mode": "policy.eval(), torch.no_grad(), fixed noise/time, no optimizer, no parameter update; CPU with the checkpoint's native dtypes (see environment.model_dtypes), loss reduced in float32", "original_action_dim": int(cfg.action_feature.shape[0]), "max_action_dim": cfg.max_action_dim,
                                  "prepare_action_pads_to": cfg.max_action_dim, "variants": variants}
    checks["C_loss_is_the_masked_reduction"] = not any(p.startswith(("forward_loss", "losses_after_in_ep_bound", "reduction_none", "corrupt_padded_variant")) for p in c_problems)
    checks["C_mask_actually_changes_the_loss"] = not any(p.startswith(("masked_loss_equals", "loss_with_and_without", "mask_removed")) for p in c_problems)
    checks["C_all_padded_gives_zero_loss"] = not any(p.startswith("all_padded") for p in c_problems)
    checks["C_valid_action_sensitivity"] = not any(p.startswith("corrupting_a_valid") for p in c_problems)
    cnt_policy.restore()
    cnt_core.restore()
    metrics["C"] = {"policy_forward_calls": cnt_policy.calls, "core_model_forward_calls_total": cnt_core.calls, "core_model_forward_calls_direct": cnt_core.calls - cnt_policy.calls,
                    "note": "every policy.forward calls policy.model.forward once; the direct core calls are the per-element loss recomputations (FR28-01: real counters)", "seconds": round(time.perf_counter() - t3, 1)}
    if c_problems:
        problems["C"] = c_problems[:10]
    rep["passed"] = all(checks.values())
    return rep
