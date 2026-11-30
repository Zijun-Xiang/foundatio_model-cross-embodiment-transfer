"""CLI: schema / timing / split check of a LeRobot v3 dataset directory (offline, read-only, no video decoding).

Usage: PYTHONUTF8=1 .venv/Scripts/python.exe scripts/m3_dataset_check.py --root <dataset_dir> [--fps 20] [--out report.json]
Exit 0 iff every typed check passes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nexarm_transfer.dataset_check import ExpectedSchema, check_dataset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rep = check_dataset(args.root, ExpectedSchema(fps=args.fps))
    d = rep.as_dict()
    d["root"] = str(Path(args.root).resolve())
    if args.out:
        Path(args.out).write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"passed": d["passed"], "failures": d["failures"], "n_checks": len(d["checks"]), "notes": d["notes"]}, ensure_ascii=False))
    return 0 if rep.passed else 1


if __name__ == "__main__":
    sys.exit(main())
