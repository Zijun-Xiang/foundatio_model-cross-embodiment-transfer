"""Acceptance evaluation for scripts/m0_offline_smolvla_check.py (FR1-04, Codex round 2 item 4).

Pure functions over the JSON reports so that every failure path can be unit-tested with
injected faults and without downloading a model. The script sets ok / exit code ONLY from
these results.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _get(d: Any, *path: str, default: Any = None) -> Any:
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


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


@dataclass
class AcceptanceResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"passed": self.passed, "failures": list(self.failures), "checks": dict(self.checks)}


def _within(x: Any, tol: float) -> bool:
    return _num(x) and x <= tol


def evaluate_replay(replay: Any, expected_run_id: str | None, expected_input_sha256: str | None, criteria: AcceptanceCriteria) -> AcceptanceResult:
    """Checks a replay (fresh-process reload) report against the primary run it must belong to."""
    c: dict[str, bool] = {}
    c["replay_report_present"] = isinstance(replay, dict)
    if not c["replay_report_present"]:
        return AcceptanceResult(False, ["replay_report_present"], c)
    c["replay_ok_flag"] = replay.get("ok") is True
    c["replay_run_id_matches"] = bool(expected_run_id) and replay.get("run_id") == expected_run_id
    c["replay_input_sha256_matches"] = bool(expected_input_sha256) and replay.get("input_sha256") == expected_input_sha256
    c["replay_revision_matches"] = replay.get("revision") == criteria.expected_revision
    c["replay_fresh_process"] = _get(replay, "replay", "process") == "fresh python process"
    c["replay_chunk_diff_within_tol"] = _within(_get(replay, "replay", "chunk_max_abs_diff_vs_primary"), criteria.replay_max_abs_diff)
    c["replay_actions_diff_within_tol"] = _within(_get(replay, "replay", "actions_max_abs_diff_vs_primary"), criteria.replay_max_abs_diff)
    c["replay_shape"] = list(_get(replay, "replay", "shape", default=[]) or []) == list(criteria.expected_chunk_shape)
    c["target12_independent_reload_state_within_tol"] = _within(_get(replay, "target12_reload", "normalized_state_max_abs_diff"), criteria.target12_reload_tol)
    c["target12_independent_reload_roundtrip_within_tol"] = _within(_get(replay, "target12_reload", "roundtrip_max_abs_diff"), criteria.target12_roundtrip_tol)
    c["replay_hardware_connected_false"] = replay.get("hardware_connected") is False
    failures = [k for k, v in c.items() if not v]
    return AcceptanceResult(not failures, failures, c)


def evaluate_primary(report: Any, replay: Any, criteria: AcceptanceCriteria) -> AcceptanceResult:
    """Full acceptance of a primary run: load keys, shapes, finiteness, tolerances, subprocess and replay binding."""
    c: dict[str, bool] = {}
    if not isinstance(report, dict):
        return AcceptanceResult(False, ["report_not_a_dict"], {"report_not_a_dict": False})
    run_id = report.get("run_id")
    c["run_id_present"] = isinstance(run_id, str) and len(run_id) >= 8
    c["revision_pinned"] = report.get("revision") == criteria.expected_revision and _get(report, "download", "revision_requested") == criteria.expected_revision
    c["hardware_connected_false"] = report.get("hardware_connected") is False
    c["no_exception"] = not report.get("error")

    w = report.get("weights")
    c["weights_section_present"] = isinstance(w, dict) and "missing_keys" in w and "unexpected_keys" in w
    if c["weights_section_present"]:
        c["missing_keys_allowlisted"] = set(w.get("missing_keys") or []) <= set(criteria.allowed_missing_keys)
        c["unexpected_keys_allowlisted"] = set(w.get("unexpected_keys") or []) <= set(criteria.allowed_unexpected_keys)
        c["total_params_positive"] = _num(w.get("total_params")) and w.get("total_params") > 0
    else:
        c["missing_keys_allowlisted"] = False
        c["unexpected_keys_allowlisted"] = False
        c["total_params_positive"] = False

    inf = report.get("inference") or {}
    c["chunk_shape"] = list(inf.get("chunk_shape_normalized") or []) == list(criteria.expected_chunk_shape)
    c["actions_shape"] = list(inf.get("actions_shape_unnormalized") or []) == list(criteria.expected_chunk_shape)
    c["actions_finite"] = inf.get("finite") is True and _num(inf.get("actions_min")) and _num(inf.get("actions_max"))
    c["repeat_same_noise_within_tol"] = _within(inf.get("repeat_same_noise_max_abs_diff"), criteria.repeat_max_abs_diff)
    c["input_sha256_present"] = isinstance(report.get("input_sha256"), str) and len(report.get("input_sha256")) == 64

    sub = report.get("replay_subprocess") or {}
    c["replay_subprocess_exit_zero"] = sub.get("exit_code") == 0

    t = report.get("target12_processor") or {}
    c["target12_norm_matches_project"] = _within(t.get("normalized_state_matches_project_meanstd_max_abs_diff"), criteria.target12_norm_tol)
    c["target12_left_right_differ"] = t.get("left_right_differ_after_normalization") is True
    c["target12_roundtrip_within_tol"] = _within(t.get("action_roundtrip_max_abs_diff"), criteria.target12_roundtrip_tol)
    c["target12_same_process_reload_within_tol"] = _within(t.get("reload_normalized_state_max_abs_diff"), criteria.target12_reload_tol) and _within(t.get("reload_roundtrip_max_abs_diff"), criteria.target12_roundtrip_tol)

    rep = evaluate_replay(replay, run_id, report.get("input_sha256"), criteria)
    for k, v in rep.checks.items():
        c[f"replay.{k}"] = v

    failures = [k for k, v in c.items() if not v]
    return AcceptanceResult(not failures, failures, c)
