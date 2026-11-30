"""FR4-04: the offline check script's artefact binding helpers on a synthetic run directory (no torch, no model).

Builds the 13-file layout the real run produces (model, config, 4 processor configs, 4 statistics safetensors
referenced through `state_file`, 3 tensors), then perturbs it the way the reviewer did (statistics +100 -> new bytes),
removes, adds and re-points files, and checks that verify_binding() reports each discrepancy.
"""
import importlib.util
import json
from pathlib import Path

import pytest

from nexarm_transfer.offline_acceptance import REQUIRED_ARTEFACT_KEYS, AcceptanceCriteria, manifest_complete, state_files_closed

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "m0_offline_smolvla_check.py"
STATS = {
    "reload_test/policy_preprocessor.json": ["reload_test/policy_preprocessor_step_5_normalizer_processor.safetensors"],
    "reload_test/policy_postprocessor.json": ["reload_test/policy_postprocessor_step_0_unnormalizer_processor.safetensors"],
    "target12/policy_preprocessor.json": ["target12/policy_preprocessor_step_5_normalizer_processor.safetensors"],
    "target12/policy_postprocessor.json": ["target12/policy_postprocessor_step_0_unnormalizer_processor.safetensors"],
}


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("m0_offline_smolvla_check", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _config(state_file: str, pre: bool) -> dict:
    steps = [{"registry_name": "device_processor", "config": {}}]
    norm = {"registry_name": "normalizer_processor" if pre else "unnormalizer_processor", "config": {}, "state_file": state_file}
    return {"name": "policy_preprocessor" if pre else "policy_postprocessor", "steps": [norm] + steps if not pre else steps + [norm]}


def build_run(d: Path) -> None:
    (d / "reload_test").mkdir(parents=True)
    (d / "target12").mkdir()
    (d / "reload_test" / "model.safetensors").write_bytes(b"model" * 100)
    (d / "reload_test" / "config.json").write_text(json.dumps({"type": "smolvla"}), encoding="utf-8")
    for cfg_key, refs in STATS.items():
        (d / cfg_key).write_text(json.dumps(_config(refs[0].rsplit("/", 1)[-1], "preprocessor" in cfg_key)), encoding="utf-8")
        (d / refs[0]).write_bytes(b"stats:" + refs[0].encode())
    for name in ("offline_batch.pt", "offline_actions.pt", "target12_batch.pt"):
        (d / name).write_bytes(name.encode() * 3)


@pytest.fixture
def run_dir(tmp_path, mod):
    d = tmp_path / "run"
    build_run(d)
    man = mod.artefact_manifest(d)
    refs = mod.processor_state_files(d, man)
    (d / "artifact_manifest.json").write_text(json.dumps({"run_id": "r", "n_files": len(man), "files": man, "processor_state_files": refs}), encoding="utf-8")
    return d, man, refs


def test_manifest_covers_all_13_files_and_state_files_are_derived_from_the_configs(run_dir):
    d, man, refs = run_dir
    assert len(man) == 13 and set(REQUIRED_ARTEFACT_KEYS) <= set(man)
    assert refs == STATS
    assert state_files_closed(man, refs) and manifest_complete(man, refs, AcceptanceCriteria(expected_revision="x"))


def test_unperturbed_copy_binds(run_dir, mod):
    d, man, refs = run_dir
    b = mod.verify_binding(d, man)
    assert b["ok"] and b["n_files"] == 13 and b["actual"] == man and b["state_files"] == refs
    assert all(b[k] == [] for k in ("missing", "extra", "changed", "state_files_unresolved", "missing_required"))


@pytest.mark.parametrize("key", [v[0] for v in STATS.values()])
def test_each_statistics_file_change_is_detected(run_dir, mod, key):
    d, man, _ = run_dir
    p = d / key
    p.write_bytes(p.read_bytes() + b"+100")          # the reviewer's perturbation changes the bytes -> new sha
    b = mod.verify_binding(d, man)
    assert not b["ok"] and b["changed"] == [key] and b["missing"] == [] and b["extra"] == []


def test_paired_target12_statistics_change_is_detected(run_dir, mod):
    d, man, _ = run_dir
    keys = [STATS["target12/policy_preprocessor.json"][0], STATS["target12/policy_postprocessor.json"][0]]
    for k in keys:
        (d / k).write_bytes(b"shifted mean +100 " + k.encode())
    b = mod.verify_binding(d, man)
    assert not b["ok"] and b["changed"] == sorted(keys)


def test_missing_extra_and_unresolved_state_file_are_detected(run_dir, mod):
    d, man, _ = run_dir
    (d / STATS["reload_test/policy_postprocessor.json"][0]).unlink()
    (d / "target12" / "stray.safetensors").write_bytes(b"x")
    b = mod.verify_binding(d, man)
    assert not b["ok"]
    assert b["missing"] == [STATS["reload_test/policy_postprocessor.json"][0]]
    assert b["extra"] == ["target12/stray.safetensors"]
    assert b["state_files_unresolved"] == [STATS["reload_test/policy_postprocessor.json"][0]]


def test_config_repointed_to_an_unlisted_state_file_is_detected(run_dir, mod):
    d, man, _ = run_dir
    cfg_path = d / "target12/policy_preprocessor.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["steps"][-1]["state_file"] = "elsewhere.safetensors"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    b = mod.verify_binding(d, man)
    assert not b["ok"] and "target12/elsewhere.safetensors" in b["state_files_unresolved"] and "target12/policy_preprocessor.json" in b["changed"]


def test_missing_required_and_missing_parent_manifest_fail(run_dir, mod):
    d, man, _ = run_dir
    (d / "offline_actions.pt").unlink()
    b = mod.verify_binding(d, man)
    assert not b["ok"] and b["missing_required"] == ["offline_actions.pt"] and b["missing"] == ["offline_actions.pt"]
    b2 = mod.verify_binding(d, None)
    assert not b2["ok"] and b2["n_expected"] == 0


def test_processor_state_files_lists_unreadable_configs(run_dir, mod):
    d, man, _ = run_dir
    (d / "target12/policy_postprocessor.json").write_text("{not json", encoding="utf-8")
    refs = mod.processor_state_files(d, mod.artefact_manifest(d))
    assert refs["target12/policy_postprocessor.json"][0].startswith("<unreadable:")
    assert not state_files_closed(mod.artefact_manifest(d), refs)
