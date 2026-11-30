"""Trajectory visualisation for a LeRobot v3 dataset (M3 deliverable "若干完整可视化轨迹"), dependency-light (PIL only).

For each selected episode: one PNG with 12 joint traces of observation.state (solid) and action (dashed) against time,
one row per arm (left 6 / right 6), raw units with the declared limits as the y-range. Plus one PNG with per-joint
histograms over the whole dataset (saturation at the raw limits is visible as end bins). No video decoding.

Usage: PYTHONUTF8=1 .venv/Scripts/python.exe scripts/m3_trajectory_plots.py --root <dataset_dir> --out <dir> [--episodes 0 1 2] [--max-episodes 5]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nexarm_transfer.contracts import dual_arm_feature_names  # noqa: E402

PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75)]


def _font(size=14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def load(root: Path):
    import pyarrow as pa

    files = sorted((root / "data").rglob("*.parquet"))
    t = pa.concat_tables([pq.read_table(f) for f in files], promote_options="default")
    cols = {k: np.asarray(t.column(k).to_pylist()) for k in ("timestamp", "episode_index", "frame_index")}
    st = np.asarray(t.column("observation.state").to_pylist(), dtype=float)
    ac = np.asarray(t.column("action").to_pylist(), dtype=float)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    return cols, st, ac, info


def plot_episode(ep: int, ts, st, ac, names, limits, out: Path, fps: int):
    W, H, M, R = 1400, 700, 60, 170          # R = right margin for the joint legend
    img = Image.new("RGB", (W, H), (250, 250, 252))
    d = ImageDraw.Draw(img)
    f = _font()
    lo, hi = limits
    panels = [(0, 6, "left arm"), (6, 12, "right arm")]
    ph = (H - 3 * M) // 2
    t0, t1 = float(ts.min()), float(max(ts.max(), ts.min() + 1e-6))
    for k, (a, b, label) in enumerate(panels):
        y0 = M + k * (ph + M)
        d.rectangle([M, y0, W - R, y0 + ph], outline=(120, 120, 120))
        d.text((M, y0 - 18), f"episode {ep} - {label}: state solid, action dashed; y = raw units [{lo:.0f}, {hi:.0f}]", fill=(20, 20, 20), font=f)
        for j in range(a, b):
            col = PALETTE[j % 6]

            def xy(t, v):
                return (M + (t - t0) / (t1 - t0) * (W - M - R), y0 + ph - (min(max(v, lo), hi) - lo) / (hi - lo) * ph)

            pts = [xy(t, v) for t, v in zip(ts, st[:, j])]
            if len(pts) > 1:
                d.line(pts, fill=col, width=2)
            pa_ = [xy(t, v) for t, v in zip(ts, ac[:, j])]
            for i in range(0, len(pa_) - 1, 2):
                d.line([pa_[i], pa_[i + 1]], fill=col, width=1)
            d.text((W - R + 6, y0 + (j - a) * 16), names[j], fill=col, font=_font(11))
        d.text((M, y0 + ph + 2), f"t = {t0:.2f} .. {t1:.2f} s ({len(ts)} frames @ {fps} Hz)", fill=(60, 60, 60), font=_font(11))
    img.save(out)


def plot_histograms(st, names, limits, out: Path, bins=40):
    W, H, M = 1400, 900, 40
    img = Image.new("RGB", (W, H), (250, 250, 252))
    d = ImageDraw.Draw(img)
    lo, hi = limits
    cw, ch = (W - 2 * M) // 4, (H - 2 * M) // 3
    for j in range(12):
        cx, cy = M + (j % 4) * cw, M + (j // 4) * ch
        h, edges = np.histogram(np.clip(st[:, j], lo, hi), bins=bins, range=(lo, hi))
        hm = max(1, h.max())
        d.rectangle([cx + 10, cy + 20, cx + cw - 10, cy + ch - 20], outline=(150, 150, 150))
        bw = (cw - 20) / bins
        for i, v in enumerate(h):
            x0 = cx + 10 + i * bw
            d.rectangle([x0, cy + ch - 20 - v / hm * (ch - 45), x0 + bw - 1, cy + ch - 20], fill=PALETTE[j % 6])
        sat = float(((st[:, j] <= lo) | (st[:, j] >= hi)).mean())
        d.text((cx + 10, cy + 2), f"{names[j]}  n={len(st)}  saturation={sat:.3%}", fill=(20, 20, 20), font=_font(12))
    img.save(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, nargs="*", default=None)
    ap.add_argument("--max-episodes", type=int, default=5)
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=4095.0)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols, st, ac, info = load(root)
    names = list(info["features"]["observation.state"].get("names") or dual_arm_feature_names())
    fps = int(info.get("fps", 0))
    eps = sorted(set(int(e) for e in cols["episode_index"]))
    chosen = args.episodes if args.episodes is not None else eps[: args.max_episodes]
    written = []
    for e in chosen:
        sel = cols["episode_index"] == e
        if not sel.any():
            continue
        p = out / f"episode_{e:04d}_state_action.png"
        plot_episode(e, cols["timestamp"][sel], st[sel], ac[sel], names, (args.lo, args.hi), p, fps)
        written.append(str(p))
    ph = out / "state_histograms.png"
    plot_histograms(st, names, (args.lo, args.hi), ph)
    written.append(str(ph))
    (out / "plots_index.json").write_text(json.dumps({"root": str(root), "episodes": chosen, "files": written, "note": "raw units; synthetic or real as per the dataset; no video decoding"}, indent=2), encoding="utf-8")
    print(json.dumps({"written": len(written), "out": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
