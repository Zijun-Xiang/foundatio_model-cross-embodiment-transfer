"""action_is_pad through the locked training input chain: DataLoader/collate -> processor -> SmolVLA.forward (M3, round 28).
Offline; stage C loads the cached checkpoint on CPU (~1 min) and is skipped when NEXARM_SKIP_MODEL_TESTS=1."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bundle_recorder import FPS, run_rehearsal  # noqa: E402

from nexarm_transfer.dataset_check import ExpectedSchema, check_dataset  # noqa: E402
from nexarm_transfer.mask_chain import check_loader_batch, check_processed_batch, expected_masks, mask_chain_check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "m3_mask_chain_check.py"
CHUNK = 10


@pytest.fixture(scope="module")
def stalled_dataset(tmp_path_factory):
    ds = tmp_path_factory.mktemp("maskchain") / "ds"
    run_rehearsal(ds, episodes=((100.0, 30), (200.0, 14)), stall={"wrist_right": (100.4, 100.8)}, train=(0,))
    assert check_dataset(ds, ExpectedSchema(fps=FPS)).passed
    return ds


def test_expected_masks_follow_segment_ends():
    segs = [{"row_from": 0, "row_to": 3}, {"row_from": 3, "row_to": 10}]
    assert expected_masks([0, 2, 3], segs, 4) == [[False, False, False, True], [False, True, True, True], [False, False, False, False]]


def test_stages_a_and_b_keep_the_mask_and_its_values(stalled_dataset):
    rep = mask_chain_check(stalled_dataset, chunk=CHUNK, batch_size=2, max_batches=4, run_model=False)
    assert rep["passed"], rep["problems"]
    assert rep["checks"]["A_mask_present_bool_shaped_and_segment_consistent"] and rep["checks"]["A_padding_exercised"] and rep["checks"]["B_mask_survives_processor_unchanged"]
    fb = rep["stages"]["A_loader"]["first_batch"]
    assert fb["keys"]["action_is_pad"] == {"shape": [2, CHUNK], "dtype": "bool"} and fb["keys"]["action"] == {"shape": [2, CHUNK, 12], "dtype": "float32"}
    dt = rep["stages"]["A_loader"]["delta_timestamps"]
    assert dt["action"] == [i / FPS for i in range(CHUNK)] and all(dt[k] == [0.0] for k in dt if k != "action")   # resolve_delta_timestamps: action chunk + current-step observations, as the train script
    assert "NormalizerProcessorStep" in rep["stages"]["B_processor"]["steps"] and rep["stages"]["B_processor"]["first_batch_keys"]["action_is_pad"] == {"shape": [2, CHUNK], "dtype": "bool"}
    assert rep["metrics"]["A"]["padded_positions"] > 0


def test_loader_and_processor_checks_fail_on_mutated_batches(stalled_dataset):
    import torch

    from nexarm_transfer.mask_chain import _ensure_vendor
    _ensure_vendor()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    segs = json.loads((stalled_dataset / "meta" / "nexarm_segments.json").read_text(encoding="utf-8"))["segments"]
    ds = LeRobotDataset("local/t", root=stalled_dataset, delta_timestamps={"action": [i / FPS for i in range(CHUNK)]}, download_videos=False)
    items = [ds[i] for i in range(2)]
    batch = torch.utils.data._utils.collate.default_collate(items)
    idx = [int(x) for x in batch["index"].tolist()]
    exp_m = expected_masks(idx, segs, CHUNK)
    exp_a = batch["action"].tolist()
    assert check_loader_batch(batch, CHUNK, 12, exp_m, exp_a) == []
    nomask = {k: v for k, v in batch.items() if k != "action_is_pad"}
    assert "action_is_pad_missing_from_batch" in check_loader_batch(nomask, CHUNK, 12, exp_m, exp_a)
    asint = dict(batch, action_is_pad=batch["action_is_pad"].to(torch.int64))
    assert any(p.startswith("action_is_pad_dtype") for p in check_loader_batch(asint, CHUNK, 12, exp_m, exp_a))
    flipped = dict(batch, action_is_pad=~batch["action_is_pad"])
    assert "action_is_pad_values_differ_from_segment_expectation" in check_loader_batch(flipped, CHUNK, 12, exp_m, exp_a)
    shifted = dict(batch, action_is_pad=torch.roll(batch["action_is_pad"], 1, dims=1))
    assert "action_is_pad_values_differ_from_segment_expectation" in check_loader_batch(shifted, CHUNK, 12, exp_m, exp_a) or shifted["action_is_pad"].tolist() == exp_m
    stats = ds.meta.stats
    fake_proc = dict(batch)
    fake_proc.pop("action_is_pad")
    assert check_processed_batch(batch, fake_proc, stats, 12) == ["action_is_pad_dropped_by_processor"]
    fake_proc = dict(batch, action_is_pad=~batch["action_is_pad"], **{"observation.language.tokens": torch.zeros(2, 3, dtype=torch.int64), "observation.language.attention_mask": torch.ones(2, 3, dtype=torch.bool)})
    probs = check_processed_batch(batch, fake_proc, stats, 12)
    assert "action_is_pad_values_or_shape_changed_by_processor" in probs and "action_not_normalised_with_dataset_stats" in probs


@pytest.mark.skipif(os.environ.get("NEXARM_SKIP_MODEL_TESTS") == "1", reason="model stage skipped by env")
def test_stage_c_loss_is_the_masked_reduction_on_the_cached_checkpoint(stalled_dataset, tmp_path):
    out = tmp_path / "mask_chain.json"
    r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(stalled_dataset), "--chunk", str(CHUNK), "--batch-size", "2", "--max-batches", "1", "--out", str(out)], capture_output=True, text=True, encoding="utf-8", timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["passed"] and all(rep["checks"].values()), rep["problems"]
    c = rep["stages"]["C_training_entry"]
    by = {v["name"]: v for v in c["variants"]}
    assert by["baseline_with_mask"]["padded_positions"] > 0 and abs(by["baseline_with_mask"]["loss"] - by["baseline_with_mask"]["manual_masked"]) < 1e-5
    assert by["baseline_with_mask"]["loss"] != by["baseline_with_mask"]["manual_unmasked_mean"]
    assert "losses_after_in_ep_bound" in by["baseline_with_mask"]["loss_dict"] and "losses_after_in_ep_bound" not in by["mask_removed_negative_control"]["loss_dict"]
    assert abs(by["mask_removed_negative_control"]["loss"] - by["baseline_with_mask"]["manual_unmasked_mean"]) < 1e-5
    assert by["all_padded"]["loss"] == 0.0 and by["corrupt_one_valid_action"]["delta_vs_baseline"] != 0.0
    assert by["corrupt_padded_actions"]["mean_loss_at_padded_positions"] > by["corrupt_padded_actions"]["mean_loss_at_valid_positions"]
    assert rep["environment"]["model_params"] > 4e8 and rep["environment"]["hf_hub_offline"] == "1" and c["original_action_dim"] == 12
