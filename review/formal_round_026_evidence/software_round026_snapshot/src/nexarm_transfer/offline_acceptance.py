"""Acceptance evaluation for scripts/m0_offline_smolvla_check.py (FR1-04, FR2-03, FR2-04, FR4-04).

Pure functions over the JSON reports so every failure path can be unit-tested with injected
faults and without downloading a model. The script sets ok / exit code ONLY from these results.

Rules:
  * field TYPES are validated before any threshold: key lists must be lists of str (null, "",
    wrong containers fail), shapes lists of ints, flags exactly True/False, exit codes ints
  * every absolute error must satisfy 0 <= value <= tol (negative or non-finite fails)
  * the replay report must carry the same run_id, input sha256 AND an artefact sha256 manifest
    identical to the parent's; the parent must record the downloaded model's sha256
  * round 6 (FR4-04): the artefact manifest is compared as a COMPLETE SET: same keys (no missing,
    no extra) and every hash equal, not just the REQUIRED_ARTEFACT_KEYS. The set must be closed
    under the processor configs' `state_file` references (every statistics safetensors a processor
    config points at must be in the manifest), the parent and child must record the same
    config -> state_file map, and the child must report that it verified the files it was about
    to read against the parent's manifest BEFORE loading anything (artifact_binding.ok).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

REQUIRED_ARTEFACT_KEYS = (
    "reload_test/model.safetensors",
    "reload_test/config.json",
    "reload_test/policy_preprocessor.json",
    "reload_test/policy_postprocessor.json",
    "offline_batch.pt",
    "offline_actions.pt",
    "target12/policy_preprocessor.json",
    "target12/policy_postprocessor.json",
    "target12_batch.pt",
)
PROCESSOR_CONFIG_NAMES = ("policy_preprocessor.json", "policy_postprocessor.json")
BINDING_LIST_FIELDS = ("missing", "extra", "changed", "state_files_unresolved", "missing_required")
_SHA_LEN = 64


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _str_list(x: Any) -> bool:
    return isinstance(x, list) and all(isinstance(s, str) and s != "" for s in x)


def _int_list(x: Any) -> bool:
    return isinstance(x, list) and len(x) > 0 and all(_int(v) and v > 0 for v in x)


def _sha(x: Any) -> bool:
    return isinstance(x, str) and len(x) == _SHA_LEN and all(c in "0123456789abcdef" for c in x)


def _get(d: Any, *path: str, default: Any = None) -> Any:
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def _err_ok(x: Any, tol: float) -> bool:
    """Absolute error check: must be a finite number with 0 <= x <= tol."""
    return _num(x) and 0.0 <= x <= tol


@dataclass(frozen=True)
class AcceptanceCriteria:
    expected_revision: str
    expected_chunk_shape: tuple[int, ...] = (1, 50, 6)
    allowed_missing_keys: frozenset[str] = frozenset()
    allowed_unexpected_keys: frozenset[str] = frozenset()
    repeat_max_abs_diff: float = 1e-6
    replay_max_abs_diff: float = 1e-5
    target12_norm_tol: float = 1e-4
    target12_roundtrip_tol: float = 1e-3
    target12_reload_tol: float = 1e-5
    required_artefacts: tuple[str, ...] = REQUIRED_ARTEFACT_KEYS


@dataclass
class AcceptanceResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"passed": self.passed, "failures": list(self.failures), "checks": dict(self.checks)}


# ----------------------------------------------------------------------------- artefact manifest (FR2-04 / FR4-04)
def processor_config_keys(man: Any) -> set[str]:
    if not isinstance(man, dict):
        return set()
    return {k for k in man if isinstance(k, str) and k.rsplit("/", 1)[-1] in PROCESSOR_CONFIG_NAMES}


def manifest_well_formed(man: Any) -> bool:
    return isinstance(man, dict) and len(man) > 0 and all(isinstance(k, str) and k != "" and _sha(v) for k, v in man.items())


def state_files_closed(man: Any, state_files: Any) -> bool:
    """state_files = {processor config key: [state_file keys]} must name EVERY processor config in the manifest,
    list at least one statistics file per config, and every listed file must be a manifest key."""
    if not manifest_well_formed(man) or not isinstance(state_files, dict):
        return False
    configs = processor_config_keys(man)
    if not configs or set(state_files) != configs:
        return False
    for refs in state_files.values():
        if not isinstance(refs, list) or not refs or not all(isinstance(r, str) and r in man for r in refs):
            return False
    return True


def manifest_complete(man: Any, state_files: Any, criteria: AcceptanceCriteria) -> bool:
    return manifest_well_formed(man) and all(k in man for k in criteria.required_artefacts) and state_files_closed(man, state_files)


def manifest_equal(a: Any, b: Any) -> bool:
    """Full-set equality: identical key sets and identical hashes (an extra, missing or changed file fails)."""
    return isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b) and all(a[k] == b[k] for k in a)


def binding_verified(binding: Any, man: Any) -> bool:
    """The child's own pre-load verification: ok flag True, every discrepancy list empty, file count equals its manifest."""
    if not isinstance(binding, dict) or binding.get("ok") is not True or not isinstance(man, dict):
        return False
    if not all(isinstance(binding.get(f), list) and binding.get(f) == [] for f in BINDING_LIST_FIELDS):
        return False
    return _int(binding.get("n_files")) and binding.get("n_files") == len(man)


def evaluate_replay(replay: Any, expected_run_id: str | None, expected_input_sha256: str | None, criteria: AcceptanceCriteria,
                    expected_artefacts: Any = None, expected_state_files: Any = None) -> AcceptanceResult:
    """Checks a replay (fresh-process reload) report against the primary run it must belong to."""
    c: dict[str, bool] = {}
    c["replay_report_present"] = isinstance(replay, dict)
    if not c["replay_report_present"]:
        return AcceptanceResult(False, ["replay_report_present"], c)
    c["replay_ok_flag"] = replay.get("ok") is True
    c["replay_run_id_matches"] = isinstance(expected_run_id, str) and len(expected_run_id) >= 8 and replay.get("run_id") == expected_run_id
    c["replay_input_sha256_matches"] = _sha(expected_input_sha256) and replay.get("input_sha256") == expected_input_sha256
    c["replay_revision_matches"] = replay.get("revision") == criteria.expected_revision
    c["replay_fresh_process"] = _get(replay, "replay", "process") == "fresh python process"
    c["replay_chunk_diff_within_tol"] = _err_ok(_get(replay, "replay", "chunk_max_abs_diff_vs_primary"), criteria.replay_max_abs_diff)
    c["replay_actions_diff_within_tol"] = _err_ok(_get(replay, "replay", "actions_max_abs_diff_vs_primary"), criteria.replay_max_abs_diff)
    shape = _get(replay, "replay", "shape")
    c["replay_shape"] = _int_list(shape) and list(shape) == list(criteria.expected_chunk_shape)
    c["target12_independent_reload_state_within_tol"] = _err_ok(_get(replay, "target12_reload", "normalized_state_max_abs_diff"), criteria.target12_reload_tol)
    c["target12_independent_reload_roundtrip_within_tol"] = _err_ok(_get(replay, "target12_reload", "roundtrip_max_abs_diff"), criteria.target12_roundtrip_tol)
    c["replay_hardware_connected_false"] = replay.get("hardware_connected") is False
    man = replay.get("artifact_sha256")
    sf = replay.get("processor_state_files")
    c["replay_artifact_manifest_complete"] = manifest_complete(man, sf, criteria)
    c["replay_artifact_manifest_matches_primary"] = (
        manifest_complete(expected_artefacts, expected_state_files, criteria) and c["replay_artifact_manifest_complete"] and manifest_equal(man, expected_artefacts)
    )
    c["replay_state_files_match_primary"] = state_files_closed(man, sf) and sf == expected_state_files
    c["replay_artifact_binding_verified"] = binding_verified(replay.get("artifact_binding"), man)
    failures = [k for k, v in c.items() if not v]
    return AcceptanceResult(not failures, failures, c)


def evaluate_primary(report: Any, replay: Any, criteria: AcceptanceCriteria) -> AcceptanceResult:
    """Full acceptance of a primary run: types, load keys, shapes, finiteness, tolerances, subprocess, replay + artefact binding."""
    c: dict[str, bool] = {}
    if not isinstance(report, dict):
        return AcceptanceResult(False, ["report_not_a_dict"], {"report_not_a_dict": False})
    run_id = report.get("run_id")
    c["run_id_present"] = isinstance(run_id, str) and len(run_id) >= 8
    c["revision_pinned"] = report.get("revision") == criteria.expected_revision and _get(report, "download", "revision_requested") == criteria.expected_revision
    c["model_safetensors_sha256_recorded"] = _sha(_get(report, "download", "model_safetensors_sha256"))
    c["hardware_connected_false"] = report.get("hardware_connected") is False
    c["no_exception"] = not report.get("error")

    w = report.get("weights")
    c["weights_section_present"] = isinstance(w, dict)
    mk = w.get("missing_keys") if isinstance(w, dict) else None
    uk = w.get("unexpected_keys") if isinstance(w, dict) else None
    c["missing_keys_is_str_list"] = _str_list(mk)
    c["unexpected_keys_is_str_list"] = _str_list(uk)
    c["missing_keys_allowlisted"] = c["missing_keys_is_str_list"] and set(mk) <= set(criteria.allowed_missing_keys)
    c["unexpected_keys_allowlisted"] = c["unexpected_keys_is_str_list"] and set(uk) <= set(criteria.allowed_unexpected_keys)
    tp = w.get("total_params") if isinstance(w, dict) else None
    c["total_params_positive_int"] = _int(tp) and tp > 0

    inf = report.get("inference") if isinstance(report.get("inference"), dict) else {}
    cs, as_ = inf.get("chunk_shape_normalized"), inf.get("actions_shape_unnormalized")
    c["chunk_shape"] = _int_list(cs) and list(cs) == list(criteria.expected_chunk_shape)
    c["actions_shape"] = _int_list(as_) and list(as_) == list(criteria.expected_chunk_shape)
    c["actions_finite"] = inf.get("finite") is True and _num(inf.get("actions_min")) and _num(inf.get("actions_max")) and inf.get("actions_min") <= inf.get("actions_max")
    c["repeat_same_noise_within_tol"] = _err_ok(inf.get("repeat_same_noise_max_abs_diff"), criteria.repeat_max_abs_diff)
    c["input_sha256_present"] = _sha(report.get("input_sha256"))

    sub = report.get("replay_subprocess") if isinstance(report.get("replay_subprocess"), dict) else {}
    c["replay_subprocess_exit_zero"] = _int(sub.get("exit_code")) and sub.get("exit_code") == 0

    t = report.get("target12_processor") if isinstance(report.get("target12_processor"), dict) else {}
    c["target12_norm_matches_project"] = _err_ok(t.get("normalized_state_matches_project_meanstd_max_abs_diff"), criteria.target12_norm_tol)
    c["target12_left_right_differ"] = t.get("left_right_differ_after_normalization") is True
    c["target12_roundtrip_within_tol"] = _err_ok(t.get("action_roundtrip_max_abs_diff"), criteria.target12_roundtrip_tol)
    c["target12_same_process_reload_within_tol"] = _err_ok(t.get("reload_normalized_state_max_abs_diff"), criteria.target12_reload_tol) and _err_ok(t.get("reload_roundtrip_max_abs_diff"), criteria.target12_roundtrip_tol)

    man = report.get("artifact_sha256")
    sf = report.get("processor_state_files")
    c["artifact_manifest_complete"] = manifest_complete(man, sf, criteria)
    c["artifact_manifest_no_missing_required"] = report.get("artifact_manifest_missing_required") == []
    c["artifact_state_files_resolved"] = report.get("processor_state_files_unresolved") == []

    rep = evaluate_replay(replay, run_id, report.get("input_sha256"), criteria, expected_artefacts=man, expected_state_files=sf)
    for k, v in rep.checks.items():
        c[f"replay.{k}"] = v

    failures = [k for k, v in c.items() if not v]
    return AcceptanceResult(not failures, failures, c)
