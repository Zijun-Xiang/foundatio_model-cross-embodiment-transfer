"""CLI: load a synthetic rehearsal dataset with the LOCKED vendored LeRobot reader and cross-check every item against the capture
trace and the segment policy (offline, read-only, no hub access, no hardware).

Usage: PYTHONUTF8=1 .venv/Scripts/python.exe scripts/m3_reader_load_check.py --root <dataset_dir> [--chunk 10] [--out report.json]
Exit 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nexarm_transfer.reader_load import reader_load_check  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rep = reader_load_check(args.root, chunk=args.chunk, max_items=args.max_items)
    rep["command"] = " ".join([Path(sys.executable).name, Path(__file__).name] + sys.argv[1:])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"passed": rep["passed"], "checks": rep["checks"], "metrics": {k: rep["metrics"][k] for k in ("num_frames", "num_episodes", "images_checked_pixel_exact", "action_chunks_checked", "padded_chunk_positions") if k in rep["metrics"]},
                      "problems": rep.get("problems", {})}, ensure_ascii=False, default=str))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
