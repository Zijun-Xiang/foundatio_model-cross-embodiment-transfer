"""CLI: follow the locked training input chain (DataLoader / collate -> processor -> SmolVLA.forward on CPU) on a verified synthetic
rehearsal dataset and record whether action_is_pad is present, boolean, correctly shaped, segment-consistent and actually used by
the loss. Offline (HF_HUB_OFFLINE), cached checkpoint only, no optimizer, no hardware.

Usage: PYTHONUTF8=1 .venv/Scripts/python.exe scripts/m3_mask_chain_check.py --root <dataset_dir> [--chunk 10] [--batch-size 2] [--max-batches 3] [--no-model] [--out report.json]
Exit 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nexarm_transfer.mask_chain import mask_chain_check  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-batches", type=int, default=3)
    ap.add_argument("--no-model", action="store_true", help="stages A and B only (no checkpoint load, no forward)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rep = mask_chain_check(args.root, chunk=args.chunk, batch_size=args.batch_size, max_batches=args.max_batches, run_model=not args.no_model)
    rep["command"] = " ".join([Path(sys.executable).name, Path(__file__).name] + sys.argv[1:])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"passed": rep["passed"], "checks": rep["checks"], "metrics": rep["metrics"], "problems": rep.get("problems", {})}, ensure_ascii=False, default=str))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
