"""Round 31: FR30-01 (final report bound by the manifest; tamper detected) and FR30-02 (pre-step guard blocks non-finite loss / gradients
before the REAL optimizer.step inside the LOCKED lerobot_train.update_policy; entry conditions block before the update). Small CPU
models only: no GPU, no SmolVLA, no re-run of the one-step diagnostic."""
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from nexarm_transfer.train_step import (ENTRY_CHECKS_REQUIRED_BEFORE_UPDATE, CORRECTION_NAME, MANIFEST_NAME, NonFiniteBeforeStep, PreStepGuard, _ensure_vendor,  # noqa: E402
                                        entry_blockers, finalize_run, verify_run_manifest, write_binding_correction)

_ensure_vendor()
import torch  # noqa: E402
from accelerate import Accelerator  # noqa: E402
from lerobot.scripts.lerobot_train import update_policy  # noqa: E402
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker  # noqa: E402


class TinyPolicy(torch.nn.Module):
    """forward(batch) -> (loss, dict) like a PreTrainedPolicy; `mode` injects a non-finite loss or a non-finite gradient."""

    def __init__(self, mode: str = "finite"):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5]))
        self.frozen = torch.nn.Parameter(torch.tensor([3.0]), requires_grad=False)
        self.mode = mode

    def forward(self, batch, reduction="mean"):
        x = batch["x"]
        loss = (self.w * x).pow(2).sum()
        if self.mode == "nan_loss":
            loss = loss * float("nan")
        elif self.mode == "nan_grad":
            self.w.register_hook(lambda g: g * float("nan"))
        elif self.mode == "huge_grad":
            self.w.register_hook(lambda g: torch.full_like(g, 1e30))     # finite per element, but the FP32 norm (sqrt(3e60)) overflows to inf inside the locked clip
        return loss, {"loss": float(loss.detach()) if torch.isfinite(loss) else float("nan")}


def _tracker(acc):
    return MetricsTracker(1, 10, 1, {"loss": AverageMeter("loss", ":.3f"), "grad_norm": AverageMeter("grdn", ":.3f"), "lr": AverageMeter("lr", ":0.1e"), "update_s": AverageMeter("updt_s", ":.3f"), "dataloading_s": AverageMeter("data_s", ":.3f"), "gpu_mem_gb": AverageMeter("mem_gb", ":.2f")}, initial_step=0, accelerator=acc)


def _run(mode):
    torch.manual_seed(0)
    policy = TinyPolicy(mode)
    opt = torch.optim.AdamW([p for p in policy.parameters()], lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    acc = Accelerator(cpu=True, step_scheduler_with_optimizer=False)
    policy, opt, sched = acc.prepare(policy, opt, sched)
    unwrapped = acc.unwrap_model(policy)
    before = unwrapped.w.detach().clone()
    guard = PreStepGuard(unwrapped, opt, sched, acc)
    sched_before = json.dumps(sched.state_dict(), default=str)
    raised = None
    try:
        update_policy(_tracker(acc), policy, {"x": torch.tensor([1.0, 2.0, 3.0])}, opt, 10.0, accelerator=acc, lr_scheduler=sched)
    except NonFiniteBeforeStep as e:
        raised = str(e)
    finally:
        guard.restore()
    return guard, raised, before, unwrapped.w.detach().clone(), sched_before, json.dumps(sched.state_dict(), default=str), opt


def test_finite_batch_completes_exactly_one_real_step_through_the_locked_update_policy():
    guard, raised, before, after, s0, s1, opt = _run("finite")
    assert raised is None and guard.requests == 1 and guard.blocked == 0 and guard.completed == 1
    assert not torch.equal(before, after) and guard.grad_stats["all_grads_finite"] and guard.grad_stats["captured"] == "before optimizer.step" and guard.last_loss is not None
    assert s0 != s1 and len(opt.state_dict()["state"]) > 0                      # scheduler and optimizer state advanced exactly once


@pytest.mark.parametrize("mode", ["nan_loss", "nan_grad"])
def test_non_finite_loss_or_gradient_is_blocked_before_the_real_optimizer_step(mode):
    guard, raised, before, after, s0, s1, opt = _run(mode)
    assert raised is not None and guard.requests == 1 and guard.blocked == 1 and guard.completed == 0, guard.summary()
    assert torch.equal(before, after)                                                 # parameters untouched
    assert s0 == s1 and all(len(v) == 0 for v in opt.state_dict()["state"].values())  # scheduler not stepped, optimizer has no state
    assert any(r.startswith("loss_not_finite") or r.startswith("grad_not_finite") for r in guard.block_reasons)
    assert (mode == "nan_loss") == any(r.startswith("loss_not_finite") for r in guard.block_reasons) or mode == "nan_grad"


def test_entry_blockers_name_every_failed_precondition():
    ok = {k: True for k in ENTRY_CHECKS_REQUIRED_BEFORE_UPDATE}
    assert entry_blockers(ok) == []
    bad = dict(ok, mask_survives_processor=False)
    assert entry_blockers(bad) == ["mask_survives_processor"]
    assert entry_blockers({}) == list(ENTRY_CHECKS_REQUIRED_BEFORE_UPDATE)
    assert "checkpoint_keys_and_shapes_match_strictly" in ENTRY_CHECKS_REQUIRED_BEFORE_UPDATE


def test_finalize_binds_the_final_report_and_tampering_is_detected(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "inputs.pt").write_bytes(b"\x00\x01\x02")
    (out / "sub").mkdir()
    (out / "sub" / "a.json").write_text("{}", encoding="utf-8")
    rep = {"run_id": "t", "command": "python m3_train_step_check.py --x", "passed": True}
    finalize_run(out, rep)
    man = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert man["report_included"] is True and "report.json" in man["files"] and man["excluded"] == [MANIFEST_NAME] and "report_sha256_excluded" not in man
    assert verify_run_manifest(out) == []
    # the round-30 failure mode: appending a field to the report AFTER the manifest -> detected
    rep2 = dict(rep, command="python m3_train_step_check.py --x --appended-later")
    (out / "report.json").write_text(json.dumps(rep2), encoding="utf-8")
    assert verify_run_manifest(out) == ["sha256_mismatch:report.json"]
    finalize_run(out, rep2)
    assert verify_run_manifest(out) == []
    (out / "extra.bin").write_bytes(b"x")
    assert verify_run_manifest(out) == ["unlisted:extra.bin"]
    (out / "extra.bin").unlink()
    (out / "inputs.pt").write_bytes(b"\x00\x01\x03")
    assert verify_run_manifest(out) == ["sha256_mismatch:inputs.pt"]


def test_binding_correction_record_quotes_the_original_mismatch_without_touching_originals(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "model.bin").write_bytes(b"weights")
    import hashlib
    stale_report = json.dumps({"passed": True})
    (out / "report.json").write_text(stale_report, encoding="utf-8")
    declared_report_sha = hashlib.sha256(stale_report.encode()).hexdigest()
    (out / MANIFEST_NAME).write_text(json.dumps({"files": {"model.bin": hashlib.sha256(b"weights").hexdigest(), "report.json": declared_report_sha}, "report_sha256_excluded": True}), encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"passed": True, "command": "appended later"}), encoding="utf-8")   # the round-30 situation
    orig_manifest_bytes = (out / MANIFEST_NAME).read_bytes()
    orig_report_bytes = (out / "report.json").read_bytes()
    p = write_binding_correction(out, note="test")
    rec = json.loads(p.read_text(encoding="utf-8"))
    assert p.name == CORRECTION_NAME and rec["original_declared_report_sha256"] == declared_report_sha and rec["actual_report_sha256"] == hashlib.sha256(orig_report_bytes).hexdigest()
    assert rec["mismatched_entries"] == ["report.json"] and rec["original_manifest_flag_report_sha256_excluded"] is True and rec["originals_untouched"] is True
    assert (out / MANIFEST_NAME).read_bytes() == orig_manifest_bytes and (out / "report.json").read_bytes() == orig_report_bytes
    assert rec["corrected_files"]["model.bin"] == hashlib.sha256(b"weights").hexdigest() and CORRECTION_NAME not in rec["corrected_files"]


def test_real_diagnostic_early_exit_path_writes_a_bound_report_through_finalize(tmp_path):
    """The real train_step_diagnostic finalisation path (no model, no GPU): a dataset that is not a verified rehearsal (no trace / segments)
    stops before any model load and the written report.json (with the CLI command field) is bound by the manifest."""
    from nexarm_transfer.synthetic_dataset import write_synthetic_v3_dataset
    from nexarm_transfer.train_step import train_step_diagnostic
    ds = write_synthetic_v3_dataset(tmp_path / "plain")
    rep = train_step_diagnostic(tmp_path / "runs", device="cpu", dataset_root=ds, command="python m3_train_step_check.py --device cpu --dataset-root plain", run_id="earlyexit")
    out = Path(rep["out_dir"])
    assert rep["passed"] is False and rep["update_count"] == 0 and rep["optimizer_step_requests"] == 0 and "dataset" in rep["problems"]
    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["command"] == "python m3_train_step_check.py --device cpu --dataset-root plain" and saved["passed"] is False
    man = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert man["report_included"] is True and "report.json" in man["files"]
    assert verify_run_manifest(out) == []
    (out / "report.json").write_text(json.dumps(dict(saved, passed=True)), encoding="utf-8")        # tamper the final report -> detected
    assert verify_run_manifest(out) == ["sha256_mismatch:report.json"]


# ----------------------------------------------------------------------------- FR31-01 / FR31-02 (supervisor round 31)
def test_finite_elementwise_gradients_with_overflowing_clip_norm_are_blocked_before_the_real_step():
    """The reviewer's case: loss finite, every gradient element finite (1e30), but the locked FP32 clip_grad_norm_ returns inf and zeroes the
    gradients; the guard must see the norm at the clip boundary and block the real optimizer step."""
    guard, raised, before, after, s0, s1, opt = _run("huge_grad")
    assert raised is not None and guard.requests == 1 and guard.blocked == 1 and guard.completed == 0, guard.summary()
    c = guard.summary()["clip"]
    assert c["calls"] >= 1 and c["pre_clip_all_finite"] is True and c["pre_clip_norm_fp64"] == pytest.approx(1.7320508e30, rel=1e-6) and c["norm_returned_by_locked_clip"] == float("inf")
    assert any(r.startswith("grad_norm_not_finite_at_clip") for r in guard.block_reasons)
    assert torch.equal(before, after) and s0 == s1 and all(len(v) == 0 for v in opt.state_dict()["state"].values())


def test_guard_restores_clip_functions_and_finite_control_records_the_real_norm():
    import torch

    orig_torch_clip = torch.nn.utils.clip_grad_norm_
    guard, raised, before, after, s0, s1, opt = _run("finite")
    assert torch.nn.utils.clip_grad_norm_ is orig_torch_clip                      # restored after the step
    c = guard.summary()["clip"]
    assert raised is None and c["calls"] >= 1 and c["norm_problem"] is None and c["norm_returned_by_locked_clip"] == pytest.approx(c["pre_clip_norm_fp64"], rel=1e-5) and c["pre_clip_all_finite"] is True
    assert guard.completed == 1 and not torch.equal(before, after)


@pytest.mark.parametrize("mode", ["nan_loss", "nan_grad", "huge_grad"])
def test_blocked_summaries_finalize_to_strict_json_with_markers(tmp_path, mode):
    from nexarm_transfer.train_step import sanitize_non_finite
    guard, raised, *_ = _run(mode)
    assert raised is not None
    summ = guard.summary()
    rep = {"run_id": "blocked", "command": "x", "passed": False, "update_count": 0, "optimizer_steps_completed": 0, "guard": summ, "problems": {"update_blocked": raised}, "inf_test": float("inf"), "neg_inf_test": -float("inf"), "finite": 1.5, "ints": [1, 2]}
    out = tmp_path / f"run_{mode}"
    out.mkdir()
    finalize_run(out, rep)
    text = (out / "report.json").read_text(encoding="utf-8")

    def reject(c):
        raise ValueError(f"non-standard JSON constant {c}")
    loaded = json.loads(text, parse_constant=reject)                                   # strict: bare NaN / Infinity would raise here
    assert loaded["passed"] is False and loaded["optimizer_steps_completed"] == 0 and loaded["problems"]["update_blocked"].startswith(("loss_not_finite", "grad_not_finite", "grad_norm_not_finite_at_clip"))
    assert loaded["inf_test"] == {"non_finite": "+Infinity", "value": None} and loaded["neg_inf_test"] == {"non_finite": "-Infinity", "value": None} and loaded["finite"] == 1.5 and loaded["ints"] == [1, 2]
    flat = json.dumps(loaded)
    if mode == "nan_loss":
        assert loaded["guard"]["last_loss"] == {"non_finite": "NaN", "value": None}
    if mode == "huge_grad":
        assert loaded["guard"]["clip"]["norm_returned_by_locked_clip"] == {"non_finite": "+Infinity", "value": None}
    assert "NaN" not in flat.replace('"non_finite": "NaN"', "") and "Infinity" not in flat.replace('"non_finite": "+Infinity"', "").replace('"non_finite": "-Infinity"', "")
    assert verify_run_manifest(out) == []
    (out / "report.json").write_text(text.replace('"passed": false', '"passed": true'), encoding="utf-8")
    assert verify_run_manifest(out) == ["sha256_mismatch:report.json"]
    assert sanitize_non_finite({"a": [float("nan"), 2.0, {"b": float("-inf")}]}) == {"a": [{"non_finite": "NaN", "value": None}, 2.0, {"b": {"non_finite": "-Infinity", "value": None}}]}
