"""Fault-injection tests for the offline SmolVLA acceptance logic. No model download, pure dicts (FR1-04)."""
import copy

import pytest

from nexarm_transfer.offline_acceptance import AcceptanceCriteria, evaluate_primary, evaluate_replay

REV = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
RUN = "20261128T230000_abcd1234"
SHA = "a" * 64
CRIT = AcceptanceCriteria(expected_revision=REV)


def good_replay():
    return {
        "ok": True,
        "run_id": RUN,
        "input_sha256": SHA,
        "revision": REV,
        "hardware_connected": False,
        "replay": {"chunk_max_abs_diff_vs_primary": 0.0, "actions_max_abs_diff_vs_primary": 0.0, "shape": [1, 50, 6], "process": "fresh python process"},
        "target12_reload": {"normalized_state_max_abs_diff": 0.0, "roundtrip_max_abs_diff": 0.0},
    }


def good_primary():
    return {
        "run_id": RUN,
        "revision": REV,
        "download": {"revision_requested": REV},
        "hardware_connected": False,
        "input_sha256": SHA,
        "weights": {"missing_keys": [], "unexpected_keys": [], "total_params": 450046176},
        "inference": {"chunk_shape_normalized": [1, 50, 6], "actions_shape_unnormalized": [1, 50, 6], "finite": True, "actions_min": -1.2, "actions_max": 3.4, "repeat_same_noise_max_abs_diff": 0.0},
        "replay_subprocess": {"exit_code": 0},
        "target12_processor": {
            "normalized_state_matches_project_meanstd_max_abs_diff": 3.8e-06,
            "left_right_differ_after_normalization": True,
            "action_roundtrip_max_abs_diff": 0.0,
            "reload_normalized_state_max_abs_diff": 0.0,
            "reload_roundtrip_max_abs_diff": 0.0,
        },
    }


def test_good_reports_pass():
    r = evaluate_primary(good_primary(), good_replay(), CRIT)
    assert r.passed, r.failures
    assert all(r.checks.values())


@pytest.mark.parametrize(
    "mutate, expected_failure",
    [
        (lambda p: p["weights"]["missing_keys"].append("model.vlm_with_expert.lm_expert.layers.0.weight"), "missing_keys_allowlisted"),
        (lambda p: p["weights"]["unexpected_keys"].append("stray.weight"), "unexpected_keys_allowlisted"),
        (lambda p: p.pop("weights"), "weights_section_present"),
        (lambda p: p["inference"].update(finite=False), "actions_finite"),
        (lambda p: p["inference"].update(actions_min=float("nan")), "actions_finite"),
        (lambda p: p["inference"].update(chunk_shape_normalized=[1, 50, 32]), "chunk_shape"),
        (lambda p: p["inference"].update(repeat_same_noise_max_abs_diff=1e-3), "repeat_same_noise_within_tol"),
        (lambda p: p["inference"].update(repeat_same_noise_max_abs_diff=None), "repeat_same_noise_within_tol"),
        (lambda p: p["replay_subprocess"].update(exit_code=1), "replay_subprocess_exit_zero"),
        (lambda p: p.pop("replay_subprocess"), "replay_subprocess_exit_zero"),
        (lambda p: p["target12_processor"].update(normalized_state_matches_project_meanstd_max_abs_diff=0.5), "target12_norm_matches_project"),
        (lambda p: p["target12_processor"].update(left_right_differ_after_normalization=False), "target12_left_right_differ"),
        (lambda p: p["target12_processor"].update(reload_roundtrip_max_abs_diff=5.0), "target12_same_process_reload_within_tol"),
        (lambda p: p.update(revision="deadbeef"), "revision_pinned"),
        (lambda p: p["download"].update(revision_requested="main"), "revision_pinned"),
        (lambda p: p.update(hardware_connected=True), "hardware_connected_false"),
        (lambda p: p.update(error="Traceback ..."), "no_exception"),
        (lambda p: p.pop("run_id"), "run_id_present"),
        (lambda p: p.update(input_sha256="short"), "input_sha256_present"),
    ],
)
def test_primary_fault_injection(mutate, expected_failure):
    p = good_primary()
    mutate(p)
    r = evaluate_primary(p, good_replay(), CRIT)
    assert not r.passed
    assert expected_failure in r.failures, r.failures


@pytest.mark.parametrize(
    "mutate, expected_failure",
    [
        (lambda rp: rp.update(run_id="20261128T120000_stale000"), "replay_run_id_matches"),
        (lambda rp: rp.update(input_sha256="b" * 64), "replay_input_sha256_matches"),
        (lambda rp: rp.update(revision="main"), "replay_revision_matches"),
        (lambda rp: rp.update(ok=False), "replay_ok_flag"),
        (lambda rp: rp["replay"].update(chunk_max_abs_diff_vs_primary=0.01), "replay_chunk_diff_within_tol"),
        (lambda rp: rp["replay"].update(actions_max_abs_diff_vs_primary=float("inf")), "replay_actions_diff_within_tol"),
        (lambda rp: rp["replay"].update(shape=[1, 50, 12]), "replay_shape"),
        (lambda rp: rp["replay"].update(process="same process"), "replay_fresh_process"),
        (lambda rp: rp["target12_reload"].update(normalized_state_max_abs_diff=0.1), "target12_independent_reload_state_within_tol"),
        (lambda rp: rp.pop("target12_reload"), "target12_independent_reload_roundtrip_within_tol"),
        (lambda rp: rp.update(hardware_connected=True), "replay_hardware_connected_false"),
    ],
)
def test_replay_fault_injection(mutate, expected_failure):
    rp = good_replay()
    mutate(rp)
    r = evaluate_primary(good_primary(), rp, CRIT)
    assert not r.passed
    assert f"replay.{expected_failure}" in r.failures, r.failures
    r2 = evaluate_replay(rp, RUN, SHA, CRIT)
    assert expected_failure in r2.failures


def test_missing_or_stale_replay_report_fails():
    r = evaluate_primary(good_primary(), None, CRIT)
    assert not r.passed and "replay.replay_report_present" in r.failures
    stale = good_replay()
    stale["run_id"] = "older_run_00000000"
    r = evaluate_primary(good_primary(), stale, CRIT)
    assert "replay.replay_run_id_matches" in r.failures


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
