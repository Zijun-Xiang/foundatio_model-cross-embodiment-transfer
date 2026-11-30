"""Fault-injection tests for the offline SmolVLA acceptance logic (FR1-04, FR2-03, FR2-04, FR4-04). No model download."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nexarm_transfer.offline_acceptance import REQUIRED_ARTEFACT_KEYS, AcceptanceCriteria, evaluate_primary, evaluate_replay

REV = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
RUN = "20261128T230000_abcd1234"
SHA = "a" * 64
MODEL_SHA = "b" * 64
CRIT = AcceptanceCriteria(expected_revision=REV)
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "m0_offline_smolvla_check.py"

# the 4 processor configs -> the statistics safetensors they reference (FR4-04); the manifest is the 9 required + these 4
STATS = {
    "reload_test/policy_preprocessor.json": ["reload_test/policy_preprocessor_step_5_normalizer_processor.safetensors"],
    "reload_test/policy_postprocessor.json": ["reload_test/policy_postprocessor_step_0_unnormalizer_processor.safetensors"],
    "target12/policy_preprocessor.json": ["target12/policy_preprocessor_step_5_normalizer_processor.safetensors"],
    "target12/policy_postprocessor.json": ["target12/policy_postprocessor_step_0_unnormalizer_processor.safetensors"],
}
STAT_KEYS = tuple(v[0] for v in STATS.values())
ALL_KEYS = REQUIRED_ARTEFACT_KEYS + STAT_KEYS
T12_PRE, T12_POST = STATS["target12/policy_preprocessor.json"][0], STATS["target12/policy_postprocessor.json"][0]


def manifest():
    return {k: ("%02x" % i) * 32 for i, k in enumerate(ALL_KEYS, start=16)}


def state_files():
    return copy.deepcopy(STATS)


def binding():
    return {"ok": True, "n_files": len(ALL_KEYS), "n_expected": len(ALL_KEYS), "missing": [], "extra": [], "changed": [], "state_files_unresolved": [], "missing_required": []}


def good_replay():
    return {
        "ok": True, "run_id": RUN, "input_sha256": SHA, "revision": REV, "hardware_connected": False,
        "replay": {"chunk_max_abs_diff_vs_primary": 0.0, "actions_max_abs_diff_vs_primary": 0.0, "shape": [1, 50, 6], "process": "fresh python process"},
        "target12_reload": {"normalized_state_max_abs_diff": 0.0, "roundtrip_max_abs_diff": 0.0},
        "artifact_sha256": manifest(), "processor_state_files": state_files(), "artifact_binding": binding(),
    }


def good_primary():
    return {
        "run_id": RUN, "revision": REV, "download": {"revision_requested": REV, "model_safetensors_sha256": MODEL_SHA},
        "hardware_connected": False, "input_sha256": SHA,
        "weights": {"missing_keys": [], "unexpected_keys": [], "total_params": 450046176},
        "inference": {"chunk_shape_normalized": [1, 50, 6], "actions_shape_unnormalized": [1, 50, 6], "finite": True, "actions_min": -1.2, "actions_max": 3.4, "repeat_same_noise_max_abs_diff": 0.0},
        "replay_subprocess": {"exit_code": 0},
        "target12_processor": {
            "normalized_state_matches_project_meanstd_max_abs_diff": 3.8e-06, "left_right_differ_after_normalization": True,
            "action_roundtrip_max_abs_diff": 0.0, "reload_normalized_state_max_abs_diff": 0.0, "reload_roundtrip_max_abs_diff": 0.0,
        },
        "artifact_sha256": manifest(), "artifact_manifest_missing_required": [], "processor_state_files": state_files(), "processor_state_files_unresolved": [],
    }


def test_good_reports_pass():
    r = evaluate_primary(good_primary(), good_replay(), CRIT)
    assert r.passed, r.failures
    assert all(r.checks.values())
    assert len(manifest()) == 13


@pytest.mark.parametrize("mutate, expected_failure", [
    (lambda p: p["weights"]["missing_keys"].append("model.vlm_with_expert.lm_expert.layers.0.weight"), "missing_keys_allowlisted"),
    (lambda p: p["weights"]["unexpected_keys"].append("stray.weight"), "unexpected_keys_allowlisted"),
    (lambda p: p.pop("weights"), "weights_section_present"),
    # FR2-03: typing
    (lambda p: p["weights"].update(missing_keys=None), "missing_keys_is_str_list"),
    (lambda p: p["weights"].update(unexpected_keys=None), "unexpected_keys_is_str_list"),
    (lambda p: p["weights"].update(missing_keys="model.weight"), "missing_keys_is_str_list"),
    (lambda p: p["weights"].update(missing_keys=[""]), "missing_keys_is_str_list"),
    (lambda p: p["weights"].update(missing_keys=[42]), "missing_keys_is_str_list"),
    (lambda p: p["weights"].update(missing_keys={}), "missing_keys_is_str_list"),
    (lambda p: p["weights"].update(total_params=0), "total_params_positive_int"),
    (lambda p: p["weights"].update(total_params="450046176"), "total_params_positive_int"),
    (lambda p: p["weights"].update(total_params=True), "total_params_positive_int"),
    (lambda p: p["inference"].update(finite=False), "actions_finite"),
    (lambda p: p["inference"].update(finite="true"), "actions_finite"),
    (lambda p: p["inference"].update(actions_min=float("nan")), "actions_finite"),
    (lambda p: p["inference"].update(actions_min=5.0), "actions_finite"),
    (lambda p: p["inference"].update(chunk_shape_normalized=[1, 50, 32]), "chunk_shape"),
    (lambda p: p["inference"].update(chunk_shape_normalized="[1, 50, 6]"), "chunk_shape"),
    (lambda p: p["inference"].update(actions_shape_unnormalized=[1, 50.0, 6]), "actions_shape"),
    (lambda p: p["inference"].update(repeat_same_noise_max_abs_diff=1e-3), "repeat_same_noise_within_tol"),
    (lambda p: p["inference"].update(repeat_same_noise_max_abs_diff=-1e-3), "repeat_same_noise_within_tol"),
    (lambda p: p["inference"].update(repeat_same_noise_max_abs_diff=None), "repeat_same_noise_within_tol"),
    (lambda p: p["inference"].update(repeat_same_noise_max_abs_diff="0.0"), "repeat_same_noise_within_tol"),
    (lambda p: p["replay_subprocess"].update(exit_code=1), "replay_subprocess_exit_zero"),
    (lambda p: p["replay_subprocess"].update(exit_code="0"), "replay_subprocess_exit_zero"),
    (lambda p: p["replay_subprocess"].update(exit_code=False), "replay_subprocess_exit_zero"),
    (lambda p: p.pop("replay_subprocess"), "replay_subprocess_exit_zero"),
    (lambda p: p["target12_processor"].update(normalized_state_matches_project_meanstd_max_abs_diff=0.5), "target12_norm_matches_project"),
    (lambda p: p["target12_processor"].update(normalized_state_matches_project_meanstd_max_abs_diff=-0.5), "target12_norm_matches_project"),
    (lambda p: p["target12_processor"].update(left_right_differ_after_normalization=False), "target12_left_right_differ"),
    (lambda p: p["target12_processor"].update(reload_roundtrip_max_abs_diff=5.0), "target12_same_process_reload_within_tol"),
    (lambda p: p["target12_processor"].update(action_roundtrip_max_abs_diff=-1.0), "target12_roundtrip_within_tol"),
    (lambda p: p.update(revision="deadbeef"), "revision_pinned"),
    (lambda p: p["download"].update(revision_requested="main"), "revision_pinned"),
    (lambda p: p["download"].pop("model_safetensors_sha256"), "model_safetensors_sha256_recorded"),
    (lambda p: p["download"].update(model_safetensors_sha256="ABC"), "model_safetensors_sha256_recorded"),
    (lambda p: p.update(hardware_connected=True), "hardware_connected_false"),
    (lambda p: p.update(error="Traceback ..."), "no_exception"),
    (lambda p: p.pop("run_id"), "run_id_present"),
    (lambda p: p.update(input_sha256="short"), "input_sha256_present"),
    # FR2-04: artefact manifest
    (lambda p: p.pop("artifact_sha256"), "artifact_manifest_complete"),
    (lambda p: p["artifact_sha256"].pop("reload_test/model.safetensors"), "artifact_manifest_complete"),
    (lambda p: p["artifact_sha256"].update({"reload_test/model.safetensors": "notahash"}), "artifact_manifest_complete"),
    # FR4-04: statistics files must be in the set, and the set must be closed under the configs' state_file references
    (lambda p: p["artifact_sha256"].pop(T12_PRE), "artifact_manifest_complete"),
    (lambda p: p["artifact_sha256"].pop(STATS["reload_test/policy_postprocessor.json"][0]), "artifact_manifest_complete"),
    (lambda p: p.pop("processor_state_files"), "artifact_manifest_complete"),
    (lambda p: p["processor_state_files"].pop("target12/policy_preprocessor.json"), "artifact_manifest_complete"),
    (lambda p: p["processor_state_files"].update({"target12/policy_preprocessor.json": []}), "artifact_manifest_complete"),
    (lambda p: p["processor_state_files"].update({"target12/policy_preprocessor.json": ["target12/does_not_exist.safetensors"]}), "artifact_manifest_complete"),
    (lambda p: p["processor_state_files"].update({"target12/policy_preprocessor.json": "target12/x.safetensors"}), "artifact_manifest_complete"),
    (lambda p: p.update(artifact_manifest_missing_required=["reload_test/model.safetensors"]), "artifact_manifest_no_missing_required"),
    (lambda p: p.pop("artifact_manifest_missing_required"), "artifact_manifest_no_missing_required"),
    (lambda p: p.update(processor_state_files_unresolved=["target12/x.safetensors"]), "artifact_state_files_resolved"),
])
def test_primary_fault_injection(mutate, expected_failure):
    p = good_primary()
    mutate(p)
    r = evaluate_primary(p, good_replay(), CRIT)
    assert not r.passed
    assert expected_failure in r.failures, r.failures


@pytest.mark.parametrize("mutate, expected_failure", [
    (lambda rp: rp.update(run_id="20261128T120000_stale000"), "replay_run_id_matches"),
    (lambda rp: rp.update(input_sha256="b" * 64), "replay_input_sha256_matches"),
    (lambda rp: rp.update(revision="main"), "replay_revision_matches"),
    (lambda rp: rp.update(ok=False), "replay_ok_flag"),
    (lambda rp: rp.update(ok="true"), "replay_ok_flag"),
    (lambda rp: rp["replay"].update(chunk_max_abs_diff_vs_primary=0.01), "replay_chunk_diff_within_tol"),
    (lambda rp: rp["replay"].update(chunk_max_abs_diff_vs_primary=-0.01), "replay_chunk_diff_within_tol"),
    (lambda rp: rp["replay"].update(actions_max_abs_diff_vs_primary=float("inf")), "replay_actions_diff_within_tol"),
    (lambda rp: rp["replay"].update(shape=[1, 50, 12]), "replay_shape"),
    (lambda rp: rp["replay"].update(shape=None), "replay_shape"),
    (lambda rp: rp["replay"].update(process="same process"), "replay_fresh_process"),
    (lambda rp: rp["target12_reload"].update(normalized_state_max_abs_diff=0.1), "target12_independent_reload_state_within_tol"),
    (lambda rp: rp["target12_reload"].update(normalized_state_max_abs_diff=-0.1), "target12_independent_reload_state_within_tol"),
    (lambda rp: rp.pop("target12_reload"), "target12_independent_reload_roundtrip_within_tol"),
    (lambda rp: rp.update(hardware_connected=True), "replay_hardware_connected_false"),
    # FR2-04
    (lambda rp: rp.pop("artifact_sha256"), "replay_artifact_manifest_complete"),
    (lambda rp: rp["artifact_sha256"].pop("offline_batch.pt"), "replay_artifact_manifest_complete"),
    (lambda rp: rp["artifact_sha256"].update({"reload_test/model.safetensors": "c" * 64}), "replay_artifact_manifest_matches_primary"),
    (lambda rp: rp["artifact_sha256"].update({"target12/policy_preprocessor.json": "c" * 64}), "replay_artifact_manifest_matches_primary"),
    # FR4-04: every statistics file, alone and paired; extra / missing files; state_file map; the child's own binding verdict
    (lambda rp: rp["artifact_sha256"].update({STAT_KEYS[0]: "c" * 64}), "replay_artifact_manifest_matches_primary"),
    (lambda rp: rp["artifact_sha256"].update({STAT_KEYS[1]: "c" * 64}), "replay_artifact_manifest_matches_primary"),
    (lambda rp: rp["artifact_sha256"].update({STAT_KEYS[2]: "c" * 64}), "replay_artifact_manifest_matches_primary"),
    (lambda rp: rp["artifact_sha256"].update({STAT_KEYS[3]: "c" * 64}), "replay_artifact_manifest_matches_primary"),
    (lambda rp: rp["artifact_sha256"].update({T12_PRE: "c" * 64, T12_POST: "d" * 64}), "replay_artifact_manifest_matches_primary"),
    (lambda rp: rp["artifact_sha256"].update({"target12/extra_stats.safetensors": "c" * 64}), "replay_artifact_manifest_matches_primary"),
    (lambda rp: rp["artifact_sha256"].pop(T12_POST), "replay_artifact_manifest_complete"),
    (lambda rp: rp.pop("processor_state_files"), "replay_state_files_match_primary"),
    (lambda rp: rp["processor_state_files"].update({"target12/policy_postprocessor.json": [T12_PRE]}), "replay_state_files_match_primary"),
    (lambda rp: rp.pop("artifact_binding"), "replay_artifact_binding_verified"),
    (lambda rp: rp["artifact_binding"].update(ok=False), "replay_artifact_binding_verified"),
    (lambda rp: rp["artifact_binding"].update(ok="true"), "replay_artifact_binding_verified"),
    (lambda rp: rp["artifact_binding"].update(changed=[T12_PRE]), "replay_artifact_binding_verified"),
    (lambda rp: rp["artifact_binding"].update(extra=["x"]), "replay_artifact_binding_verified"),
    (lambda rp: rp["artifact_binding"].update(n_files=9), "replay_artifact_binding_verified"),
    (lambda rp: rp["artifact_binding"].pop("missing"), "replay_artifact_binding_verified"),
])
def test_replay_fault_injection(mutate, expected_failure):
    rp = good_replay()
    mutate(rp)
    r = evaluate_primary(good_primary(), rp, CRIT)
    assert not r.passed
    assert f"replay.{expected_failure}" in r.failures, r.failures
    r2 = evaluate_replay(rp, RUN, SHA, CRIT, expected_artefacts=manifest(), expected_state_files=state_files())
    assert expected_failure in r2.failures


def test_reviewer_scenario_paired_target12_statistics_shift_fails_even_with_zero_numeric_diffs():
    """FR4-04 repro: pre/post action.mean both +100 cancel in the round trip (all diffs 0) but both statistics hashes change."""
    rp = good_replay()
    rp["artifact_sha256"][T12_PRE] = "b3fa2964" + "0" * 56
    rp["artifact_sha256"][T12_POST] = "b3fa2964" + "1" * 56
    assert rp["target12_reload"] == {"normalized_state_max_abs_diff": 0.0, "roundtrip_max_abs_diff": 0.0}
    r = evaluate_primary(good_primary(), rp, CRIT)
    assert not r.passed and "replay.replay_artifact_manifest_matches_primary" in r.failures
    # and the child's own pre-load check would have reported it too
    rp["artifact_binding"].update(ok=False, changed=[T12_PRE, T12_POST])
    assert "replay.replay_artifact_binding_verified" in evaluate_primary(good_primary(), rp, CRIT).failures


def test_primary_with_old_nine_key_manifest_no_longer_passes():
    """A round-4 style report (9 required keys only, no state_file map) is not accepted any more."""
    p, rp = good_primary(), good_replay()
    for rep in (p, rp):
        rep["artifact_sha256"] = {k: v for k, v in rep["artifact_sha256"].items() if k in REQUIRED_ARTEFACT_KEYS}
        rep.pop("processor_state_files")
    r = evaluate_primary(p, rp, CRIT)
    assert not r.passed and "artifact_manifest_complete" in r.failures and "replay.replay_artifact_manifest_complete" in r.failures


def test_replay_from_a_different_run_fails_even_if_internally_consistent():
    other = good_replay()
    other["run_id"] = "20261128T220000_other001"
    other["artifact_sha256"] = {k: "d" * 64 for k in ALL_KEYS}
    r = evaluate_primary(good_primary(), other, CRIT)
    assert "replay.replay_run_id_matches" in r.failures and "replay.replay_artifact_manifest_matches_primary" in r.failures


def test_missing_or_stale_replay_report_fails():
    r = evaluate_primary(good_primary(), None, CRIT)
    assert not r.passed and "replay.replay_report_present" in r.failures
    stale = good_replay()
    stale["run_id"] = "older_run_00000000"
    assert "replay.replay_run_id_matches" in evaluate_primary(good_primary(), stale, CRIT).failures


def test_allowlist_permits_declared_keys_only():
    crit = AcceptanceCriteria(expected_revision=REV, allowed_missing_keys=frozenset({"a.b"}))
    p = good_primary()
    p["weights"]["missing_keys"] = ["a.b"]
    assert evaluate_primary(p, good_replay(), crit).checks["missing_keys_allowlisted"]
    p["weights"]["missing_keys"] = ["a.b", "c.d"]
    assert not evaluate_primary(p, good_replay(), crit).checks["missing_keys_allowlisted"]


def test_non_dict_report_fails():
    assert not evaluate_primary(None, good_replay(), CRIT).passed
    assert not evaluate_primary("text", good_replay(), CRIT).passed


def test_good_copies_are_independent():
    a, b = good_primary(), good_primary()
    a["weights"]["missing_keys"].append("x")
    assert b["weights"]["missing_keys"] == []
    assert copy.deepcopy(good_replay()) == good_replay()


# ----------------------------------------------------------------------------- end to end through the script's main (--evaluate-only, no torch)
def _run_main(tmp_path, primary, replay):
    pp = tmp_path / "primary_report.json"
    pp.write_text(json.dumps(primary), encoding="utf-8")
    args = [sys.executable, str(SCRIPT), "--evaluate-only", str(pp)]
    if replay is not None:
        rp = tmp_path / "replay_report.json"
        rp.write_text(json.dumps(replay), encoding="utf-8")
        args.append(str(rp))
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=120)
    out = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
    return r.returncode, out


def test_main_evaluate_only_passes_good_reports(tmp_path):
    code, out = _run_main(tmp_path, good_primary(), good_replay())
    assert code == 0 and out["ok"] is True and out["failures"] == []


@pytest.mark.parametrize("mutate_primary, mutate_replay", [
    (lambda p: p["weights"].update(missing_keys=None), None),
    (lambda p: p["weights"].update(missing_keys="model.weight"), None),
    (lambda p: p["inference"].update(repeat_same_noise_max_abs_diff=-1.0), None),
    (lambda p: p["inference"].update(actions_min=float("nan")), None),
    (lambda p: p["replay_subprocess"].update(exit_code=9), None),
    (lambda p: p.pop("artifact_sha256"), None),
    (lambda p: p["artifact_sha256"].pop(T12_PRE), None),
    (None, lambda rp: rp.update(run_id="stale_run_00000001")),
    (None, lambda rp: rp["artifact_sha256"].update({"reload_test/model.safetensors": "e" * 64})),
    (None, lambda rp: rp["artifact_sha256"].update({T12_PRE: "e" * 64, T12_POST: "f" * 64})),
    (None, lambda rp: rp["artifact_binding"].update(ok=False)),
    (None, "missing"),
])
def test_main_evaluate_only_fails_on_injected_faults(tmp_path, mutate_primary, mutate_replay):
    p, rp = good_primary(), good_replay()
    if mutate_primary:
        mutate_primary(p)
    if mutate_replay == "missing":
        rp = None
    elif mutate_replay:
        mutate_replay(rp)
    code, out = _run_main(tmp_path, p, rp)
    assert code == 1 and out["ok"] is False and out["failures"]
