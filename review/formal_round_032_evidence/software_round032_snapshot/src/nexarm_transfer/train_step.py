"""Bounded ONE-step parameter-update diagnostic through the LOCKED vendored training entry (M3, round 30; codex_to_claude_028).

What runs: the verified synthetic segmented dataset (built in place by nexarm_transfer.rehearsal and checked with the dataset
checker and the reader-load check) -> LeRobotDataset with delta_timestamps from resolve_delta_timestamps(policy config, meta)
-> DataLoader(batch_size=1) with the collate the train script would pick -> the first item whose action_is_pad has at least one
valid AND one padded position -> make_pre_post_processors(policy config, dataset_stats=meta.stats) -> SmolVLAPolicy from the
cached locked checkpoint (12-dim config, this dataset's camera keys), new initialisation (NOT a resume) -> optimizer and
scheduler from the policy's own presets exactly as make_optimizer_and_scheduler does (AdamW on policy.get_optim_params(),
cosine-with-warmup scaled to num_training_steps=1) -> Accelerator built as lerobot_train builds it for this config (no `dtype`
field on SmolVLAConfig -> mixed_precision None -> no autocast, no scaler) -> accelerator.prepare(policy, optimizer,
dataloader, lr_scheduler) -> EXACTLY ONE call of lerobot_train.update_policy (forward, backward, clip, optimizer.step,
scheduler.step) -> no second step, no loop.

What is recorded: the sample row (index / episode / frame / segment), the raw and processed batch tensors (saved), the mask, the
policy config, dtype histograms of trainable and frozen parameters before and after, autocast / scaler state, optimizer
hyper-parameters and the lr actually used, the loss and the pre-clip gradient norm (finite), per-parameter gradient
finiteness captured right before update_policy zeroes the gradients, the number of trainable tensors that changed and the
largest change, the proof that every frozen tensor is bitwise unchanged, exactly one optimizer.step (counted), peak VRAM, and a
sha256 manifest of everything written (checkpoint after the step, optimizer state, inputs, logs).

What is NOT claimed: training, convergence, task ability, transfer, real data or real action. If a precondition fails (no CUDA,
insufficient free memory, non-finite loss or gradients) the update is NOT forced: the diagnostic stops, records the failure and
exits non-zero, keeping whatever was written.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
import uuid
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
MIN_FREE_GIB = 4.0


def _ensure_vendor():
    try:
        import lerobot  # noqa: F401
    except Exception:  # noqa: BLE001
        if VENDOR_SRC.exists():
            sys.path.insert(0, str(VENDOR_SRC))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _param_sha256(p) -> str:
    """Bitwise hash of a parameter in ANY dtype (bf16 included: numpy has no bfloat16, so the bytes are viewed as uint8)."""
    import torch

    return hashlib.sha256(p.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _dtype_hist(named_params, only_trainable: bool | None = None) -> dict[str, Any]:
    counts: dict[str, int] = {}
    numel: dict[str, int] = {}
    n = 0
    for _, p in named_params:
        if only_trainable is not None and p.requires_grad != only_trainable:
            continue
        k = str(p.dtype).replace("torch.", "")
        counts[k] = counts.get(k, 0) + 1
        numel[k] = numel.get(k, 0) + int(p.numel())
        n += 1
    return {"tensors": n, "tensors_by_dtype": counts, "numel_by_dtype": numel}


MANIFEST_NAME = "manifest.json"
CORRECTION_NAME = "binding_correction_round31.json"


def _manifest(out: Path, exclude: tuple[str, ...] = (MANIFEST_NAME,)) -> dict[str, str]:
    """sha256 of every file under `out` except the manifest itself (and any other named exclusion). The final report IS included."""
    return {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name not in exclude}


NON_FINITE_MARKERS = {"nan": "NaN", "+inf": "+Infinity", "-inf": "-Infinity"}


def sanitize_non_finite(obj: Any) -> Any:
    """FR31-02: recursively replace non-finite floats by an explicit marker object {"non_finite": "NaN"|"+Infinity"|"-Infinity", "value": null}
    so that the final report is STRICT JSON (allow_nan=False) while NaN and +/-Inf stay distinguishable; finite numbers are untouched."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"non_finite": NON_FINITE_MARKERS["nan"], "value": None}
        if math.isinf(obj):
            return {"non_finite": NON_FINITE_MARKERS["+inf" if obj > 0 else "-inf"], "value": None}
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_non_finite(v) for v in obj]
    try:
        import numpy as _np

        if isinstance(obj, _np.generic):
            return sanitize_non_finite(obj.item())
    except Exception:  # noqa: BLE001
        pass
    return str(obj)


def strict_json_dumps(obj: Any, **kw) -> str:
    """json.dumps with allow_nan=False over a sanitized object; raises if any non-finite float slipped through."""
    return json.dumps(sanitize_non_finite(obj), allow_nan=False, **kw)


def finalize_run(out: Path, report: dict[str, Any]) -> Path:
    """FR30-01: write the COMPLETE report first, then the manifest that binds every file including report.json by its real sha256.
    Nothing may be appended to the report afterwards; callers pass their final fields (e.g. the command line) before this call.
    FR31-02: the report is strict JSON (non-finite floats become explicit markers; allow_nan=False)."""
    (out / "report.json").write_text(strict_json_dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    man = {"files": _manifest(out), "excluded": [MANIFEST_NAME], "report_included": True, "note": "generated after the final report.json; verify with nexarm_transfer.train_step.verify_run_manifest"}
    (out / MANIFEST_NAME).write_text(json.dumps(man, indent=2), encoding="utf-8")
    return out / MANIFEST_NAME


def verify_run_manifest(out: Path, manifest_name: str = MANIFEST_NAME) -> list[str]:
    """Recompute every listed file's sha256 (report.json included) and detect unlisted files. Empty list = bound."""
    out = Path(out)
    problems: list[str] = []
    try:
        man = json.loads((out / manifest_name).read_text(encoding="utf-8"))
        files = man["files"]
        assert isinstance(files, dict)
    except Exception as e:  # noqa: BLE001
        return [f"manifest_unreadable:{type(e).__name__}"]
    excluded = set(man.get("excluded", [])) | {manifest_name, CORRECTION_NAME}      # a later correction record is never part of the original binding
    if man.get("report_included") is not True or "report.json" not in files:
        problems.append("report_not_bound_by_manifest")
    actual = _manifest(out, exclude=tuple(excluded))
    for rel, sha in files.items():
        if rel not in actual:
            problems.append(f"missing:{rel}")
        elif actual[rel] != sha:
            problems.append(f"sha256_mismatch:{rel}")
    for rel in actual:
        if rel not in files:
            problems.append(f"unlisted:{rel}")
    return problems


def write_binding_correction(run_dir: Path, note: str) -> Path:
    """FR30-01 for runs that already exist: do NOT touch report.json or the original manifest; write a separate, traceable correction
    record that quotes the original manifest's declared report sha256 and the report's actual sha256, recomputes every file's sha256
    (report included) and states the mismatch. No training, no model, no optimizer is run."""
    run_dir = Path(run_dir)
    orig = json.loads((run_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    declared = orig.get("files", {})
    actual = _manifest(run_dir, exclude=(MANIFEST_NAME, CORRECTION_NAME))
    mismatches = sorted(rel for rel in set(declared) | set(actual) if declared.get(rel) != actual.get(rel))
    rec = {"kind": "binding_correction", "round": 31, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run_dir": run_dir.as_posix(), "note": note,
           "original_manifest_sha256": sha256_file(run_dir / MANIFEST_NAME), "original_manifest_flag_report_sha256_excluded": orig.get("report_sha256_excluded"),
           "original_declared_report_sha256": declared.get("report.json"), "actual_report_sha256": actual.get("report.json"),
           "mismatched_entries": mismatches, "entries_declared": len(declared), "entries_actual": len(actual), "corrected_files": actual, "originals_untouched": True}
    (run_dir / CORRECTION_NAME).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return run_dir / CORRECTION_NAME


ENTRY_CHECKS_REQUIRED_BEFORE_UPDATE = ("dataset_checker_passed", "reader_load_passed", "sample_with_valid_and_padding_found", "mask_survives_processor", "checkpoint_keys_and_shapes_match_strictly")


def entry_blockers(checks: dict[str, bool]) -> list[str]:
    """FR30-02: entry conditions that must hold BEFORE update_policy is called; any False/missing one blocks the update."""
    return [k for k in ENTRY_CHECKS_REQUIRED_BEFORE_UPDATE if checks.get(k) is not True]


class NonFiniteBeforeStep(RuntimeError):
    """Raised by the pre-step guard inside optimizer.step BEFORE the real optimizer runs."""


class PreStepGuard:
    """FR30-02: wraps a (possibly accelerator-wrapped) optimizer so that the REAL optimizer.step runs only when the last loss returned
    by policy.forward and every trainable gradient are finite. Counts requests, blocked requests and completed real steps; captures
    the gradient statistics BEFORE the step (not after zero_grad). The locked update_policy is not modified: on a block the guard
    raises NonFiniteBeforeStep out of optimizer.step, so update_policy's scheduler.step/zero_grad never run and no state advances."""

    def __init__(self, policy_unwrapped: Any, optimizer: Any, lr_scheduler: Any = None, accelerator: Any = None):
        import torch

        self.policy, self.optimizer, self.lr_scheduler, self.accelerator = policy_unwrapped, optimizer, lr_scheduler, accelerator
        self.requests = 0
        self.blocked = 0
        self.completed = 0
        self.last_loss: float | None = None
        self.block_reasons: list[str] = []
        self.grad_stats: dict[str, Any] = {}
        self.clip_calls = 0
        self.pre_clip_norm_fp64: float | None = None
        self.pre_clip_all_finite: bool | None = None
        self.clip_norm_returned: float | None = None
        self.norm_problem: str | None = None
        self._orig_step = optimizer.step
        self._orig_forward = policy_unwrapped.forward
        self._orig_clip_torch = torch.nn.utils.clip_grad_norm_
        self._orig_clip_acc = accelerator.__dict__.get("clip_grad_norm_") if accelerator is not None else None   # instance override only; class method restored by deletion
        self._acc_had_instance_attr = self._orig_clip_acc is not None

        def pre_clip_scan():
            sq = 0.0
            fin = True
            for _, p in self.policy.named_parameters():
                if p.requires_grad and p.grad is not None:
                    g = p.grad.detach()
                    fin = fin and bool(torch.isfinite(g).all())
                    sq += float(g.double().pow(2).sum().item())          # float64 accumulation: does not overflow where the locked FP32 clip does
            return math.sqrt(sq), fin

        def clip_spy(orig):
            def wrapped(parameters, max_norm, *a, **k):
                params = list(parameters)
                self.clip_calls += 1
                if self.clip_calls == 1:                                   # the outermost call sees the pre-clip gradients
                    self.pre_clip_norm_fp64, self.pre_clip_all_finite = pre_clip_scan()
                total = orig(params, max_norm, *a, **k)
                try:
                    tot = float(total.detach().float().item()) if hasattr(total, "detach") else float(total)
                except Exception:  # noqa: BLE001
                    tot = float("nan")
                self.clip_norm_returned = tot
                if not math.isfinite(tot) or self.pre_clip_norm_fp64 is None or not math.isfinite(self.pre_clip_norm_fp64) or not self.pre_clip_all_finite:
                    self.norm_problem = f"grad_norm_not_finite_at_clip:returned={tot!r},pre_clip_fp64={self.pre_clip_norm_fp64!r},pre_clip_all_finite={self.pre_clip_all_finite}"   # FR31-01
                return total
            return wrapped

        torch.nn.utils.clip_grad_norm_ = clip_spy(self._orig_clip_torch)   # covers lerobot_train's direct torch path (grad_clip_norm == 0) and accelerate's internal call
        if accelerator is not None:
            accelerator.clip_grad_norm_ = clip_spy(type(accelerator).clip_grad_norm_.__get__(accelerator))   # covers accelerator.clip_grad_norm_ (grad_clip_norm > 0)

        def forward_spy(*a, **k):
            out = self._orig_forward(*a, **k)
            loss = out[0] if isinstance(out, tuple) else out
            try:
                self.last_loss = float(loss.detach().float().item())
            except Exception:  # noqa: BLE001
                self.last_loss = float("nan")
            return out

        def guarded_step(*a, **k):
            import torch

            self.requests += 1
            reasons: list[str] = []
            if self.last_loss is None or not math.isfinite(self.last_loss):
                reasons.append(f"loss_not_finite:{self.last_loss!r}")
            n_with_grad = n_finite = n_none = 0
            sq = 0.0
            per_dtype: dict[str, int] = {}
            for n, p in self.policy.named_parameters():
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    n_none += 1
                    continue
                n_with_grad += 1
                g = p.grad.detach()
                fin = bool(torch.isfinite(g).all())
                n_finite += int(fin)
                if not fin and len(reasons) < 6:
                    reasons.append(f"grad_not_finite:{n}")
                sq += float(g.float().pow(2).sum().item())
                kk = str(g.dtype).replace("torch.", "")
                per_dtype[kk] = per_dtype.get(kk, 0) + 1
            self.grad_stats = {"captured": "before optimizer.step", "trainable_with_grad": n_with_grad, "trainable_without_grad": n_none, "all_grads_finite": n_finite == n_with_grad and n_with_grad > 0, "post_clip_global_norm": math.sqrt(sq), "grad_dtypes": per_dtype}
            if n_with_grad == 0:
                reasons.append("no_trainable_gradient")
            if self.norm_problem is not None:
                reasons.append(self.norm_problem)                          # FR31-01: the locked clip produced a non-finite norm -> the post-clip gradients are meaningless (zeros / NaN)
            if reasons:
                self.blocked += 1
                self.block_reasons = reasons
                raise NonFiniteBeforeStep("; ".join(reasons))
            out = self._orig_step(*a, **k)
            self.completed += 1
            return out

        optimizer.step = guarded_step
        policy_unwrapped.forward = forward_spy

    def restore(self) -> None:
        import torch

        self.optimizer.step = self._orig_step
        self.policy.forward = self._orig_forward
        torch.nn.utils.clip_grad_norm_ = self._orig_clip_torch
        if self.accelerator is not None:
            if self._acc_had_instance_attr:
                self.accelerator.clip_grad_norm_ = self._orig_clip_acc
            else:
                self.accelerator.__dict__.pop("clip_grad_norm_", None)

    def summary(self) -> dict[str, Any]:
        return {"step_requests_to_guard": self.requests, "step_requests_blocked_before_real_optimizer": self.blocked, "real_optimizer_steps_completed": self.completed, "block_reasons": self.block_reasons, "last_loss": self.last_loss,
                "clip": {"calls": self.clip_calls, "pre_clip_norm_fp64": self.pre_clip_norm_fp64, "pre_clip_all_finite": self.pre_clip_all_finite, "norm_returned_by_locked_clip": self.clip_norm_returned, "norm_problem": self.norm_problem}, "gradients": self.grad_stats}


def train_step_diagnostic(out_root: str | Path, device: str = "cuda", chunk: int = 10, seed: int = 20261129, cuda_memory_fraction: float = 0.75, run_id: str | None = None,
                          dataset_root: str | Path | None = None, command: str | None = None) -> dict[str, Any]:
    _ensure_vendor()
    import torch

    rep: dict[str, Any] = {"run_id": run_id or time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "_" + uuid.uuid4().hex[:8], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "command": command,
                           "requested_device": device, "chunk": chunk, "seed": seed, "checks": {}, "metrics": {}, "problems": {}, "stages": {}, "update_count": 0, "optimizer_step_requests": 0, "optimizer_steps_blocked": 0, "optimizer_steps_completed": 0, "passed": False}
    out = Path(out_root) / f"train_step_{rep['run_id']}"
    out.mkdir(parents=True, exist_ok=True)
    rep["out_dir"] = str(out)
    checks, metrics, problems, stages = rep["checks"], rep["metrics"], rep["problems"], rep["stages"]

    def finish(ok: bool) -> dict[str, Any]:
        rep["passed"] = ok and all(checks.values())
        rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        finalize_run(out, rep)                                   # FR30-01: complete report first, then the manifest binding it; nothing is appended afterwards
        return rep

    # ---- environment and preconditions (never force an update)
    import lerobot

    rep["environment"] = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                          "lerobot_path": str(Path(lerobot.__file__).resolve()), "lerobot_version": getattr(lerobot, "__version__", None), "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), "model_id": MODEL_ID, "model_revision": MODEL_REVISION}
    try:
        import accelerate
        rep["environment"]["accelerate"] = accelerate.__version__
    except Exception as e:  # noqa: BLE001
        problems["accelerate"] = f"{type(e).__name__}: {e}"
        checks["accelerate_importable"] = False
        return finish(False)
    checks["accelerate_importable"] = True
    if device == "cuda":
        if not torch.cuda.is_available():
            checks["cuda_available"] = False
            problems["cuda"] = "torch.cuda.is_available() is False"
            return finish(False)
        free, total = torch.cuda.mem_get_info()
        rep["environment"].update({"gpu": torch.cuda.get_device_name(0), "gpu_free_mib_before": round(free / 2**20), "gpu_total_mib": round(total / 2**20), "cuda_memory_fraction": cuda_memory_fraction})
        checks["cuda_available"] = True
        checks["gpu_free_memory_sufficient"] = free / 2**30 >= MIN_FREE_GIB
        if not checks["gpu_free_memory_sufficient"]:
            problems["gpu_memory"] = f"free {free / 2**30:.2f} GiB < {MIN_FREE_GIB} GiB (shared GPU; not forcing the update)"
            return finish(False)
        torch.cuda.set_per_process_memory_fraction(cuda_memory_fraction, 0)
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    # ---- dataset: build (or reuse) the verified synthetic segmented rehearsal and re-check it
    from .bundle_recorder import SEGMENTS_REL_PATH, TRACE_REL_PATH
    from .dataset_check import ExpectedSchema, check_dataset
    from .mask_chain import chw_from_feature, dtype_histogram
    from .reader_load import reader_load_check
    from .rehearsal import FPS, synthetic_rehearsal

    t0 = time.perf_counter()
    if dataset_root is None:
        ds_root = out / "dataset"
        _, tick_log = synthetic_rehearsal(ds_root, episodes=((100.0, 30), (200.0, 14)), stall={"wrist_right": (100.4, 100.8)}, train=(0,), seed=0)
        (out / "rehearsal_tick_log.json").write_text(json.dumps(tick_log), encoding="utf-8")
        stages["dataset"] = {"built_in_place": True, "root": str(ds_root), "episodes": [[100.0, 30], [200.0, 14]], "stall": {"wrist_right": [100.4, 100.8]}, "train_capture_episodes": [0]}
    else:
        ds_root = Path(dataset_root)
        stages["dataset"] = {"built_in_place": False, "root": str(ds_root)}
    try:
        dchk = check_dataset(ds_root, ExpectedSchema(fps=FPS))
        checks["dataset_checker_passed"] = bool(dchk.passed)
        stages["dataset"]["dataset_checker_failures"] = dchk.failures
        (out / "dataset_check.json").write_text(json.dumps(dchk.as_dict(), indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        rchk = reader_load_check(ds_root, chunk=chunk)
        checks["reader_load_passed"] = bool(rchk["passed"])
        stages["dataset"]["reader_checks"] = rchk["checks"]
        (out / "reader_load_check.json").write_text(json.dumps(rchk, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        stages["dataset"]["segments"] = json.loads((ds_root / SEGMENTS_REL_PATH).read_text(encoding="utf-8"))["segments"]
    except Exception as e:  # noqa: BLE001
        checks.setdefault("dataset_checker_passed", False)
        checks.setdefault("reader_load_passed", False)
        problems["dataset"] = f"dataset verification raised {type(e).__name__}: {str(e)[:200]}; not training on unverified data"
        return finish(False)
    stages["dataset"]["seconds"] = round(time.perf_counter() - t0, 2)
    if not (checks["dataset_checker_passed"] and checks["reader_load_passed"]):
        problems["dataset"] = "dataset or reader check failed; not training on unverified data"
        return finish(False)
    info = json.loads((ds_root / "meta" / "info.json").read_text(encoding="utf-8"))
    reh = info["nexarm_rehearsal"]
    cams = list(reh["camera_role_to_feature"].values())
    n_action = len(info["features"]["action"]["names"])

    # ---- policy config, dataset with the train script's delta timestamps, DataLoader with its collate
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.utils.collate import lerobot_collate_fn

    cfg = SmolVLAConfig(input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(12,)), **{k: PolicyFeature(type=FeatureType.VISUAL, shape=chw_from_feature(info["features"][k])) for k in cams}},
                        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(n_action,))}, device=device, chunk_size=chunk, n_action_steps=chunk)
    stages["policy_config"] = {"input_features": {k: list(v.shape) for k, v in cfg.input_features.items()}, "output_features": {k: list(v.shape) for k, v in cfg.output_features.items()}, "chunk_size": cfg.chunk_size, "device": device,
                               "train_expert_only": cfg.train_expert_only, "freeze_vision_encoder": cfg.freeze_vision_encoder, "train_state_proj": cfg.train_state_proj, "use_amp_field": getattr(cfg, "use_amp", None), "has_dtype_field": hasattr(cfg, "dtype"),
                               "optimizer_preset": {"lr": cfg.optimizer_lr, "betas": list(cfg.optimizer_betas), "eps": cfg.optimizer_eps, "weight_decay": cfg.optimizer_weight_decay, "grad_clip_norm": cfg.optimizer_grad_clip_norm},
                               "scheduler_preset": {"warmup_steps": cfg.scheduler_warmup_steps, "decay_steps": cfg.scheduler_decay_steps, "decay_lr": cfg.scheduler_decay_lr}}
    ds0 = LeRobotDataset("local/nexarm_synthetic_rehearsal", root=ds_root, download_videos=False)
    delta = resolve_delta_timestamps(cfg, ds0.meta)
    ds = LeRobotDataset("local/nexarm_synthetic_rehearsal", root=ds_root, delta_timestamps=delta, download_videos=False)
    has_lang = bool(getattr(ds.meta, "has_language_columns", False))
    collate_fn = lerobot_collate_fn if has_lang else None
    dataloader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
    segs = stages["dataset"]["segments"]
    seg_for = {g: s for s in segs for g in range(int(s["row_from"]), int(s["row_to"]))}
    chosen = None
    for bi, batch in enumerate(dataloader):
        m = batch["action_is_pad"][0]
        if bool(m.any()) and bool((~m).any()):
            chosen = (bi, batch)
            break
    if chosen is None:
        problems["sample"] = "no item with both valid and padded positions"
        checks["sample_with_valid_and_padding_found"] = False
        return finish(False)
    checks["sample_with_valid_and_padding_found"] = True
    bi, batch = chosen
    g_idx = int(batch["index"][0].item())
    import pyarrow.parquet as pq

    trace = pq.read_table(ds_root / TRACE_REL_PATH).to_pydict()
    ti = {int(trace["index"][i]): i for i in range(len(trace["index"]))}[g_idx]
    stages["sample"] = {"dataloader_position": bi, "index": g_idx, "episode_index": int(batch["episode_index"][0]), "frame_index": int(batch["frame_index"][0]), "segment": seg_for[g_idx], "capture_episode": int(trace["capture_episode_index"][ti]),
                        "capture_row": int(trace["capture_row_index"][ti]), "tick_now_s": trace["tick_now_s"][ti], "action_is_pad": batch["action_is_pad"][0].tolist(), "valid_positions": int((~batch["action_is_pad"][0]).sum()), "padded_positions": int(batch["action_is_pad"][0].sum()),
                        "cameras": json.loads(trace["cameras_json"][ti]), "state_provenance": json.loads(trace["state_json"][ti]), "task": batch["task"][0], "delta_timestamps": delta,
                        "collate": "lerobot_collate_fn" if has_lang else "torch.default_collate (train script choice: no language columns)",
                        "raw_batch_keys": {k: ({"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} if hasattr(v, "shape") else type(v).__name__) for k, v in batch.items()}}
    torch.save({k: (v.clone() if hasattr(v, "clone") else v) for k, v in batch.items()}, out / "raw_batch.pt")

    # ---- processors as the train path builds them (no pretrained processor path)
    pre, post = make_pre_post_processors(cfg, dataset_stats=ds.meta.stats, preprocessor_overrides={"device_processor": {"device": device}})
    for cam_key in ds.meta.camera_keys:
        if cam_key in batch and batch[cam_key].dtype == torch.uint8:
            batch[cam_key] = batch[cam_key].to(dtype=torch.float32) / 255.0
    proc = pre(dict(batch))
    checks["mask_survives_processor"] = "action_is_pad" in proc and proc["action_is_pad"].dtype == torch.bool and torch.equal(proc["action_is_pad"].cpu(), batch["action_is_pad"])
    if not checks["mask_survives_processor"]:
        problems["entry"] = "action_is_pad lost or altered by the processor; update not attempted"
        checks["entry_conditions_held_before_update"] = False
        return finish(False)
    stages["processor"] = {"steps": [type(s).__name__ for s in pre.steps], "processed_keys": {k: ({"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", ""), "device": str(v.device)} if hasattr(v, "shape") else type(v).__name__) for k, v in proc.items()}}
    torch.save({k: (v.detach().cpu().clone() if hasattr(v, "detach") else v) for k, v in proc.items()}, out / "processed_batch.pt")

    # ---- policy from the cached checkpoint (new initialisation, not a resume)
    from huggingface_hub import snapshot_download
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    t1 = time.perf_counter()
    path = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=["*.json", "*.safetensors"], local_files_only=True)
    policy = SmolVLAPolicy.from_pretrained(path, config=cfg)
    from safetensors.torch import load_file

    ckpt = load_file(str(Path(path) / "model.safetensors"))
    sd = policy.state_dict()
    strict_missing = sorted(set(sd) - set(ckpt))
    strict_unexpected = sorted(set(ckpt) - set(sd))
    shape_mismatch = sorted(k for k in set(sd) & set(ckpt) if tuple(sd[k].shape) != tuple(ckpt[k].shape))
    dtype_pairs: dict[str, int] = {}
    dtype_diff_examples: list[str] = []
    for k in sorted(set(sd) & set(ckpt)):
        if sd[k].dtype != ckpt[k].dtype:
            pair = f"stored {str(ckpt[k].dtype).replace('torch.', '')} -> module {str(sd[k].dtype).replace('torch.', '')}"
            dtype_pairs[pair] = dtype_pairs.get(pair, 0) + 1
            if len(dtype_diff_examples) < 10:
                dtype_diff_examples.append(k)
    stored_hist: dict[str, int] = {}
    for t in ckpt.values():
        kk = str(t.dtype).replace("torch.", "")
        stored_hist[kk] = stored_hist.get(kk, 0) + 1
    stages["initialisation"] = {"kind": "new_initialisation_from_base_checkpoint (not a resume; no FP32 training checkpoint exists for this dataset)", "checkpoint_path": path, "checkpoint_model_sha256": sha256_file(Path(path) / "model.safetensors"),
                                "state_dict_keys": len(sd), "checkpoint_keys": len(ckpt), "missing_in_checkpoint": strict_missing[:20], "unexpected_in_checkpoint": strict_unexpected[:20], "shape_mismatch": shape_mismatch[:20],
                                "stored_tensor_dtypes": stored_hist, "stored_vs_module_dtype_differences": {"count": sum(dtype_pairs.values()), "pairs": dtype_pairs, "examples": dtype_diff_examples},
                                "note": "safetensors load_model copies each stored tensor into the module parameter's existing dtype (the vendored from_pretrained path); keys and shapes are checked strictly here, dtype differences are the known stored-BF16 -> module-FP32 copies of M0/round 28 and are recorded, not failed. The vendored train entry does no upcast; trainable expert BF16 / projections FP32 as loaded."}
    checks["checkpoint_keys_and_shapes_match_strictly"] = not strict_missing and not strict_unexpected and not shape_mismatch
    del ckpt
    blockers = entry_blockers(checks)
    checks["entry_conditions_held_before_update"] = not blockers
    if blockers:
        problems["entry"] = f"entry conditions failed before the update: {blockers}; update not attempted"
        return finish(False)
    policy.to(device)
    before_trainable = {n: p.detach().clone().cpu() for n, p in policy.named_parameters() if p.requires_grad}
    before_frozen_hash = {n: _param_sha256(p) for n, p in policy.named_parameters() if not p.requires_grad}
    stages["parameters_before"] = {"trainable": _dtype_hist(policy.named_parameters(), True), "frozen": _dtype_hist(policy.named_parameters(), False), "all": dtype_histogram(policy)}
    metrics["model_load_seconds"] = round(time.perf_counter() - t1, 1)

    # ---- optimizer / scheduler exactly as make_optimizer_and_scheduler with the policy presets and num_training_steps = 1
    params = policy.get_optim_params()
    optimizer = cfg.get_optimizer_preset().build(params)
    lr_scheduler = cfg.get_scheduler_preset().build(optimizer, 1)
    stages["optimizer"] = {"type": type(optimizer).__name__, "param_groups": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items() if k != "params"} | {"n_params": len(g["params"]), "n_params_requires_grad": sum(1 for p in g["params"] if p.requires_grad)} for g in optimizer.param_groups],
                           "scheduler": type(lr_scheduler).__name__ if lr_scheduler is not None else None, "num_training_steps_for_scheduler": 1, "lr_at_step0": optimizer.param_groups[0]["lr"], "grad_clip_norm": cfg.optimizer_grad_clip_norm}

    # ---- accelerator exactly as lerobot_train builds it for this config
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    policy_dtype = getattr(cfg, "dtype", None)
    mixed_precision = {"bfloat16": "bf16", "float16": "fp16", "float32": "no"}.get(policy_dtype)
    accelerator = Accelerator(step_scheduler_with_optimizer=False, mixed_precision=mixed_precision, kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)], cpu=(device == "cpu"))
    policy, optimizer, dataloader, lr_scheduler = accelerator.prepare(policy, optimizer, dataloader, lr_scheduler)
    stages["accelerator"] = {"mixed_precision_requested": mixed_precision, "mixed_precision_effective": str(accelerator.mixed_precision), "autocast_enabled": accelerator.mixed_precision not in (None, "no"), "scaler": type(accelerator.scaler).__name__ if accelerator.scaler is not None else None,
                             "device": str(accelerator.device), "num_processes": accelerator.num_processes, "distributed_type": str(accelerator.distributed_type)}

    # ---- EXACTLY ONE update through the vendored update_policy; gradients captured right before it zeroes them
    from lerobot.scripts.lerobot_train import update_policy
    from lerobot.utils.logging_utils import AverageMeter, MetricsTracker

    tracker = MetricsTracker(1, len(ds), ds.meta.total_episodes, {"loss": AverageMeter("loss", ":.3f", reduction="mean"), "grad_norm": AverageMeter("grdn", ":.3f"), "lr": AverageMeter("lr", ":0.1e"),
                                                                    "update_s": AverageMeter("updt_s", ":.3f", reduction="max"), "dataloading_s": AverageMeter("data_s", ":.3f", reduction="max"), "gpu_mem_gb": AverageMeter("mem_gb", ":.2f", reduction="max")}, initial_step=0, accelerator=accelerator)
    unwrapped = accelerator.unwrap_model(policy)
    guard = PreStepGuard(unwrapped, optimizer, lr_scheduler, accelerator)   # FR30-02 / FR31-01: non-finite loss, gradients or clip norm block the REAL optimizer.step before it runs
    lr_before_update = float(optimizer.param_groups[0]["lr"])          # the lr the single optimizer.step uses (update_policy steps the scheduler AFTER it)
    sched_state_before = json.dumps(lr_scheduler.state_dict(), default=str) if lr_scheduler is not None else None
    t2 = time.perf_counter()
    blocked_exc: str | None = None
    try:
        tracker, output_dict = update_policy(tracker, policy, proc, optimizer, cfg.optimizer_grad_clip_norm, accelerator=accelerator, lr_scheduler=lr_scheduler)
    except NonFiniteBeforeStep as e:
        blocked_exc = str(e)
        output_dict = None
    except Exception as e:  # noqa: BLE001
        problems["update_policy"] = f"{type(e).__name__}: {e}"
        checks["update_policy_ran"] = False
        guard.restore()
        rep["guard"] = guard.summary()
        rep["optimizer_step_requests"], rep["optimizer_steps_blocked"], rep["optimizer_steps_completed"] = guard.requests, guard.blocked, guard.completed
        return finish(False)
    finally:
        guard.restore()
    metrics["update_seconds"] = round(time.perf_counter() - t2, 2)
    rep["guard"] = guard.summary()
    rep["optimizer_step_requests"], rep["optimizer_steps_blocked"], rep["optimizer_steps_completed"] = guard.requests, guard.blocked, guard.completed
    rep["update_count"] = guard.completed
    grad_stats = guard.grad_stats
    if blocked_exc is not None:
        checks["update_policy_ran"] = True
        checks["non_finite_blocked_before_real_step"] = guard.completed == 0 and guard.blocked == 1
        checks["state_not_advanced_after_block"] = (json.dumps(lr_scheduler.state_dict(), default=str) if lr_scheduler is not None else None) == sched_state_before and all(len(v) == 0 for v in optimizer.state_dict().get("state", {}).values())
        problems["update_blocked"] = blocked_exc
        stages["update"] = {"blocked_before_real_optimizer_step": True, "reasons": guard.block_reasons, "last_loss": guard.last_loss, "gradients": grad_stats, "lr_used_for_the_step": None}
        return finish(False)
    checks["update_policy_ran"] = True
    checks["exactly_one_optimizer_step"] = guard.requests == 1 and guard.completed == 1 and guard.blocked == 0
    loss_val, grad_norm_val, lr_after = float(tracker.loss.val), float(tracker.grad_norm.val), float(tracker.lr.val)
    checks["loss_finite"] = math.isfinite(loss_val) and guard.last_loss is not None and math.isfinite(guard.last_loss)
    checks["grad_norm_finite"] = math.isfinite(grad_norm_val)
    checks["all_parameter_grads_finite"] = bool(grad_stats.get("all_grads_finite"))
    stages["update"] = {"loss": loss_val, "grad_norm_pre_clip": grad_norm_val, "lr_used_for_the_step": lr_before_update, "lr_after_scheduler_step": lr_after,
                        "lr_note": "scheduler built with num_training_steps=1 as lerobot_train would for a 1-step run: warmup scales to 0 steps, so the step uses the peak lr; after update_policy's lr_scheduler.step() the cosine schedule is fully decayed to decay_lr", "output_dict": {k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in (output_dict or {}).items()},
                        "gradients": grad_stats, "guard": guard.summary(), "update_s": float(tracker.update_s.val), "gpu_mem_gb_peak_during_update": float(tracker.gpu_mem_gb.val) if device == "cuda" else None}

    # ---- parameter deltas: trainable changed, frozen bitwise unchanged
    changed = 0
    max_abs = 0.0
    changed_by_group: dict[str, int] = {}
    changed_by_dtype: dict[str, int] = {}
    unchanged_trainable: list[str] = []
    unchanged_info: list[dict] = []
    for n, p in unwrapped.named_parameters():
        if not p.requires_grad:
            continue
        a = before_trainable[n]
        b = p.detach().cpu()
        d = (b.float() - a.float()).abs().max().item()
        kdt = str(p.dtype).replace("torch.", "")
        if d > 0:
            changed += 1
            grp = ".".join(n.split(".")[:2])
            changed_by_group[grp] = changed_by_group.get(grp, 0) + 1
            changed_by_dtype[kdt] = changed_by_dtype.get(kdt, 0) + 1
        else:
            unchanged_trainable.append(n)
            med = float(b.float().abs().median().item())
            ulp = float(torch.finfo(p.dtype).eps) * max(med, 1e-12)
            unchanged_info.append({"name": n, "dtype": kdt, "median_abs_value": med, "approx_ulp_at_median": ulp, "lr_used": lr_before_update, "update_below_resolution": lr_before_update < ulp / 2})
        max_abs = max(max_abs, d)
    unchanged_explained = all(u["update_below_resolution"] for u in unchanged_info)
    frozen_changed = [n for n, p in unwrapped.named_parameters() if not p.requires_grad and _param_sha256(p) != before_frozen_hash[n]]
    checks["trainable_parameters_updated"] = changed > 0
    checks["every_fp32_trainable_tensor_updated"] = all(u["dtype"] != "float32" for u in unchanged_info)
    checks["unchanged_trainable_tensors_explained_by_dtype_resolution"] = unchanged_explained
    checks["frozen_parameters_unchanged"] = not frozen_changed
    stages["parameters_after"] = {"trainable": _dtype_hist(unwrapped.named_parameters(), True), "frozen": _dtype_hist(unwrapped.named_parameters(), False), "trainable_tensors_changed": changed, "trainable_tensors_unchanged": len(unchanged_trainable),
                                 "changed_by_group": changed_by_group, "changed_by_dtype": changed_by_dtype, "max_abs_change": max_abs, "unchanged_trainable": unchanged_info[:40],
                                 "unchanged_note": "an AdamW first step moves a weight by about lr; a BF16 weight near 1.0 has a resolution (ulp) of ~7.8e-3, so a 1e-4 update rounds to no change - these are the expert layer-norm weights; this is BF16 resolution of the vendored path as loaded, not a masking effect",
                                 "frozen_tensors_changed": len(frozen_changed), "frozen_changed_examples": frozen_changed[:10]}
    if device == "cuda":
        metrics["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        metrics["gpu_free_mib_after"] = round(torch.cuda.mem_get_info()[0] / 2**20)

    # ---- persist states for review
    t3 = time.perf_counter()
    unwrapped.save_pretrained(out / "checkpoint_after_step")
    torch.save({"optimizer": optimizer.state_dict(), "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None, "scaler": accelerator.scaler.state_dict() if accelerator.scaler is not None else None, "step": 1,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None}, out / "optimizer_after_step.pt")
    metrics["save_seconds"] = round(time.perf_counter() - t3, 1)
    stages["artefacts"] = {"checkpoint_after_step": "checkpoint_after_step/ (save_pretrained: config.json + model.safetensors)", "optimizer_after_step": "optimizer_after_step.pt", "inputs": ["raw_batch.pt", "processed_batch.pt", "dataset/"], "checks": ["dataset_check.json", "reader_load_check.json"], "manifest": "manifest.json (sha256 of every file except itself)"}
    return finish(True)
