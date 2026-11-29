"""CLI: bounded ONE-step parameter-update diagnostic through the locked vendored update_policy (forward, backward, clip, one
optimizer.step) on a verified synthetic segmented dataset, with every input, state and metric written under
outputs/m3/train_step_<id>/ and a sha256 manifest. GPU allowed (root's decision, codex_to_claude_028); never forces an update
when a precondition or a finiteness check fails. Not a training claim.

Usage: PYTHONUTF8=1 .venv/Scripts/python.exe scripts/m3_train_step_check.py [--out-root outputs/m3] [--device cuda|cpu] [--chunk 10] [--seed N] [--memory-fraction 0.75] [--dataset-root <existing verified dataset>]
Exit 0 iff every check passes and exactly one update ran.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nexarm_transfer.train_step import train_step_diagnostic, verify_run_manifest, write_binding_correction  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(ROOT / "outputs" / "m3"))
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--memory-fraction", type=float, default=0.75)
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--rebind", default=None, metavar="RUN_DIR", help="FR30-01: write a separate binding-correction record for an EXISTING run (no training, originals untouched) and exit")
    ap.add_argument("--verify", default=None, metavar="RUN_DIR", help="recompute every sha256 of an existing run's manifest (report included) and exit 0 iff bound")
    args = ap.parse_args()
    if args.verify:
        probs = verify_run_manifest(Path(args.verify))
        print(json.dumps({"run_dir": args.verify, "bound": not probs, "problems": probs}, ensure_ascii=False))
        return 0 if not probs else 1
    if args.rebind:
        p = write_binding_correction(Path(args.rebind), note="round 31 correction for FR30-01: the original manifest was generated before the CLI appended `command` to report.json, so its report entry did not bind the final file; originals kept, hashes recomputed, nothing re-run")
        rec = json.loads(p.read_text(encoding="utf-8"))
        print(json.dumps({"correction": str(p), "original_declared_report_sha256": rec["original_declared_report_sha256"], "actual_report_sha256": rec["actual_report_sha256"], "mismatched_entries": rec["mismatched_entries"]}, ensure_ascii=False))
        return 0
    command = " ".join([Path(sys.executable).name, Path(__file__).name] + sys.argv[1:])
    rep = train_step_diagnostic(args.out_root, device=args.device, chunk=args.chunk, seed=args.seed, cuda_memory_fraction=args.memory_fraction, run_id=args.run_id, dataset_root=args.dataset_root, command=command)
    print(json.dumps({"passed": rep["passed"], "out_dir": rep["out_dir"], "update_count": rep["update_count"], "optimizer_step_requests": rep["optimizer_step_requests"], "optimizer_steps_blocked": rep["optimizer_steps_blocked"], "optimizer_steps_completed": rep["optimizer_steps_completed"],
                      "manifest_self_check": verify_run_manifest(Path(rep["out_dir"])), "checks": rep["checks"], "problems": rep.get("problems", {}),
                      "update": rep.get("stages", {}).get("update"), "parameters_after": {k: v for k, v in rep.get("stages", {}).get("parameters_after", {}).items() if k in ("trainable_tensors_changed", "trainable_tensors_unchanged", "max_abs_change", "frozen_tensors_changed")}}, ensure_ascii=False, default=str))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
