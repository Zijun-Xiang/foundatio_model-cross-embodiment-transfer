"""Light tests for the round-30 one-step diagnostic helpers and the shared rehearsal module. The GPU diagnostic itself is run by
scripts/m3_train_step_check.py and reviewed from its outputs/m3/train_step_<id>/ report; it is not part of the pytest suite."""
import json
from pathlib import Path

import pytest

from nexarm_transfer.dataset_check import ExpectedSchema, check_dataset
from nexarm_transfer.rehearsal import FPS, synthetic_rehearsal
from nexarm_transfer.train_step import MIN_FREE_GIB, _dtype_hist, _param_sha256


def test_param_sha256_handles_bf16_and_changes_with_values():
    import torch

    a = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16))
    b = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16))
    c = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.5], dtype=torch.bfloat16))
    assert _param_sha256(a) == _param_sha256(b) != _param_sha256(c)
    f = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))
    assert _param_sha256(f) != _param_sha256(a) and len(_param_sha256(f)) == 64


def test_dtype_hist_splits_trainable_and_frozen():
    import torch

    m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2).to(torch.bfloat16))
    for p in m[1].parameters():
        p.requires_grad_(False)
    tr = _dtype_hist(m.named_parameters(), True)
    fr = _dtype_hist(m.named_parameters(), False)
    assert tr == {"tensors": 2, "tensors_by_dtype": {"float32": 2}, "numel_by_dtype": {"float32": 15}}
    assert fr == {"tensors": 2, "tensors_by_dtype": {"bfloat16": 2}, "numel_by_dtype": {"bfloat16": 8}}
    assert _dtype_hist(m.named_parameters())["tensors"] == 4 and MIN_FREE_GIB > 0


def test_shared_rehearsal_module_builds_the_same_verified_dataset(tmp_path):
    ds = tmp_path / "ds"
    rec, log = synthetic_rehearsal(ds, episodes=((100.0, 30), (200.0, 14)), stall={"wrist_right": (100.4, 100.8)}, train=(0,), seed=0)
    r = check_dataset(ds, ExpectedSchema(fps=FPS))
    assert r.passed, r.failures
    segs = json.loads((ds / "meta" / "nexarm_segments.json").read_text(encoding="utf-8"))["segments"]
    assert len(segs) == 3 and [s["n_rows"] for s in segs] == [8, 14, 14] and sum(1 for l in log if not l["accepted"]) == 8   # same shape as the pytest fixture of rounds 26-29
    assert rec.state_source == "guarded_follower_samples" and json.loads((ds / "meta" / "nexarm_stats_record.json").read_text(encoding="utf-8"))["generator"]["parameters"]["rehearsal_seed"] == 0


@pytest.mark.skipif(True, reason="the GPU one-step diagnostic is run through scripts/m3_train_step_check.py and reviewed from its report, not from pytest")
def test_gpu_one_step_diagnostic_placeholder():
    pass
