"""FR4-04 negative / positive controls for the artefact binding, on INDEPENDENT COPIES of a finished run.

Never touches the original run directory or the HF cache. For each control it copies the run directory, optionally
perturbs files in the copy (the reviewer's probe: target12 pre/post action.mean + 100, which cancels in the numeric
round trip), then runs the real child (`--replay`, fresh process, cached model) and the final acceptance
(`--evaluate-only PRIMARY REPLAY`) on the copy and records both exit codes and the binding verdict.

Expected: perturbed copies -> child exit 1 BEFORE loading (artifact_binding.changed lists the files) and
evaluate-only exit 1 with the FR4-04 checks failing; the unperturbed copy -> child exit 0 and evaluate-only exit 0.

Usage: PYTHONUTF8=1 .venv/Scripts/python.exe scripts/m0_artifact_binding_negative_control.py --run-id <run_id> [--device cuda|cpu]
Out:   outputs/m0/fr4_04_controls/<run_id>/{controls.json, <control>/...}
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "m0" / "smolvla_runs"
SCRIPT = ROOT / "scripts" / "m0_offline_smolvla_check.py"
sys.path.insert(0, str(ROOT / "src"))

T12_PRE = "target12/policy_preprocessor_step_5_normalizer_processor.safetensors"
T12_POST = "target12/policy_postprocessor_step_0_unnormalizer_processor.safetensors"
BASE_PRE = "reload_test/policy_preprocessor_step_5_normalizer_processor.safetensors"
BASE_POST = "reload_test/policy_postprocessor_step_0_unnormalizer_processor.safetensors"


def shift_action_mean(path: Path, delta: float) -> dict:
    """Add `delta` to every element of the action mean tensor inside a lerobot normalizer state file (safetensors)."""
    from safetensors.torch import load_file, save_file

    t = load_file(str(path))
    keys = [k for k in t if k.startswith("action.") and k.endswith("mean")] or [k for k in t if "action" in k and "mean" in k]
    if not keys:
        raise RuntimeError(f"no action mean tensor in {path.name}: keys={sorted(t)}")
    for k in keys:
        t[k] = t[k] + delta
    save_file(t, str(path))
    return {"file": path.name, "shifted_keys": keys, "delta": delta}


def sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], timeout: int = 1800) -> dict:
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout, cwd=str(ROOT))
    return {"cmd": cmd, "exit_code": r.returncode, "stdout_tail": r.stdout[-1200:], "stderr_tail": r.stderr[-800:]}


def control(name: str, src: Path, out_root: Path, device: str, perturb) -> dict:
    dst = out_root / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for f in ("replay_report.json",):
        (dst / f).unlink(missing_ok=True)   # the child must produce a fresh one
    stats = (T12_PRE, T12_POST, BASE_PRE, BASE_POST)
    before = {k: sha256(dst / k) for k in stats}
    perturbation = perturb(dst) if perturb else []
    after = {k: (sha256(dst / k) if (dst / k).exists() else "<missing>") for k in stats}
    child = run([sys.executable, str(SCRIPT), "--replay", "--device", device, "--run-dir", str(dst), "--run-id", src.name])
    rp = dst / "replay_report.json"
    replay = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    ev = run([sys.executable, str(SCRIPT), "--evaluate-only", str(dst / "primary_report.json"), str(rp)] if rp.exists() else [sys.executable, str(SCRIPT), "--evaluate-only", str(dst / "primary_report.json")])
    ev_out = {}
    try:
        ev_out = json.loads(ev["stdout_tail"].strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        pass
    binding = (replay or {}).get("artifact_binding")
    loaded_model = bool((replay or {}).get("replay"))
    return {
        "control": name, "copy": str(dst), "perturbation": perturbation,
        "stats_sha256_before": before, "stats_sha256_after": after, "changed_files": sorted(k for k in before if before[k] != after[k]),
        "child": child, "child_artifact_binding": binding, "child_loaded_model": loaded_model,
        "child_error_head": ((replay or {}).get("error") or "")[-400:],
        "evaluate_only": ev, "evaluate_only_result": ev_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    src = RUNS / args.run_id
    if not (src / "artifact_manifest.json").exists():
        print(f"no manifest in {src}", file=sys.stderr)
        return 2
    out_root = ROOT / "outputs" / "m0" / "fr4_04_controls" / args.run_id
    out_root.mkdir(parents=True, exist_ok=True)

    def paired_t12(d: Path):
        return [shift_action_mean(d / T12_PRE, 100.0), shift_action_mean(d / T12_POST, 100.0)]

    def single_t12_pre(d: Path):
        return [shift_action_mean(d / T12_PRE, 100.0)]

    def base_post_only(d: Path):
        return [shift_action_mean(d / BASE_POST, 100.0)]

    def missing_base_pre(d: Path):
        (d / BASE_PRE).unlink()
        return [{"removed": BASE_PRE}]

    def extra_file(d: Path):
        (d / "target12" / "extra_stats.safetensors").write_bytes(b"\0" * 64)
        return [{"added": "target12/extra_stats.safetensors"}]

    controls = [
        ("positive_unperturbed_copy", None),
        ("negative_target12_pre_and_post_action_mean_plus100", paired_t12),
        ("negative_target12_pre_action_mean_plus100", single_t12_pre),
        ("negative_base_post_action_mean_plus100", base_post_only),
        ("negative_base_pre_stats_missing", missing_base_pre),
        ("negative_extra_file_in_target12", extra_file),
    ]
    results = [control(n, src, out_root, args.device, p) for n, p in controls]
    expectations = []
    for r in results:
        positive = r["control"].startswith("positive")
        exp_child, exp_ev = (0, 0) if positive else (1, 1)
        ok = r["child"]["exit_code"] == exp_child and r["evaluate_only"]["exit_code"] == exp_ev
        if not positive:
            ok = ok and r["child_loaded_model"] is False and isinstance(r["child_artifact_binding"], dict) and r["child_artifact_binding"].get("ok") is False
        else:
            ok = ok and r["child_loaded_model"] is True and r["child_artifact_binding"].get("ok") is True
        expectations.append({"control": r["control"], "expected_child_exit": exp_child, "expected_evaluate_only_exit": exp_ev, "ok": ok})
    all_ok = all(e["ok"] for e in expectations)
    summary = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source_run": str(src), "source_untouched_sha256": {k: sha256(src / k) for k in (T12_PRE, T12_POST, BASE_PRE, BASE_POST)},
               "device": args.device, "hardware_connected": False, "all_ok": all_ok, "expectations": expectations, "controls": results}
    (out_root / "controls.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"all_ok": all_ok, "expectations": expectations, "out": str(out_root / "controls.json")}, indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
