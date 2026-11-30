"""Dependency-light structural preview of the camera stand assembly (PNG) from assembly_manifest.json + the exported STLs.

Software rasteriser: every instance mesh is placed with the manifest pose (rotate about global X, Y, Z in degrees, then
translate), projected along a chosen view direction, flat-shaded and painted back-to-front with PIL. No OpenGL, no cairo.

Run:  .venv-cad\\Scripts\\python.exe cad\\camera_stand\\render_preview.py
Out:  cad/camera_stand/out/preview_iso.png, preview_front.png, preview_side.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"


def rot_xyz(deg):
    rx, ry, rz = (math.radians(a) for a in deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def view_basis(direction):
    d = np.array(direction, dtype=float)
    d /= np.linalg.norm(d)                       # viewing direction (from the eye INTO the scene)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(up, d)) > 0.99:
        up = np.array([0.0, -1.0, 0.0])
    right = np.cross(d, up)
    right /= np.linalg.norm(right)
    up2 = np.cross(right, d)
    return right, up2, d


def render(manifest, direction, path, size=(1600, 1200), title="", crop_z_min=-80.0):
    right, up, d = view_basis(direction)
    tris, cols, depth = [], [], []
    light = np.array([0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    for inst in manifest["instances"]:
        m = trimesh.load(ROOT / inst["stl"], force="mesh")
        R = rot_xyz(inst["rotation_deg_xyz"])
        v = (R @ m.vertices.T).T + np.array(inst["translation_mm"])
        f = m.faces
        if inst["part"] == "desk_nominal_reference":
            # show only a band of the desk around the clamp to keep the picture readable
            keep = (v[f].mean(axis=1)[:, 0] > 150) & (v[f].mean(axis=1)[:, 0] < 650) & (v[f].mean(axis=1)[:, 1] > 350)
            f = f[keep]
        p = v[f]                                  # (n, 3, 3)
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        nn = np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        n = n / nn
        shade = 0.45 + 0.55 * np.clip(np.abs(n @ light), 0, 1)
        rgba = inst.get("color_rgba", [0.6, 0.6, 0.6, 1.0])
        base = np.array(rgba[:3]) * 255
        alpha = rgba[3] if len(rgba) > 3 else 1.0
        if not inst.get("printed", True) and inst["part"] != "desk_nominal_reference":
            alpha = min(alpha, 0.6)
        col = (base[None, :] * shade[:, None]).clip(0, 255)
        x = p @ right
        y = p @ up
        z = p @ d
        tris.append(np.stack([x, y], axis=-1))
        cols.append(np.concatenate([col, np.full((len(col), 1), alpha * 255)], axis=1))
        depth.append(z.mean(axis=1))
    T = np.concatenate(tris)
    Cc = np.concatenate(cols)
    Z = np.concatenate(depth)
    order = np.argsort(-Z)                        # far first (larger z along the view direction = farther)
    mins = T.reshape(-1, 2).min(axis=0)
    maxs = T.reshape(-1, 2).max(axis=0)
    W, H = size
    margin = 60
    scale = min((W - 2 * margin) / (maxs[0] - mins[0]), (H - 2 * margin - 40) / (maxs[1] - mins[1]))
    img = Image.new("RGBA", size, (248, 248, 250, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    def to_px(pt):
        return (margin + (pt[0] - mins[0]) * scale, H - margin - (pt[1] - mins[1]) * scale)

    for i in order:
        pts = [to_px(pt) for pt in T[i]]
        c = tuple(int(v) for v in Cc[i])
        draw.polygon(pts, fill=c)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    draw.text((20, 12), title, fill=(20, 20, 20, 255), font=font)
    img.convert("RGB").save(path)
    return path


def main() -> int:
    man = json.loads((OUT / "assembly_manifest.json").read_text(encoding="utf-8"))
    a = man["achieved"]
    label = f"ZED Mini camera stand - GEOMETRY ONLY candidate; camera centre {a['achieved_camera_centre_mm']} mm, {a['camera_height_above_desk_mm']} mm above the desk, pitch {a['pitch_deg']} deg; nothing print-fit/load validated"
    outs = [
        render(man, (-1, 1, -0.55), OUT / "preview_iso.png", title=label),
        render(man, (0, 1, -0.05), OUT / "preview_front.png", title="front view (operator side, looking +Y)"),
        render(man, (-1, 0, -0.05), OUT / "preview_side.png", title="side view (looking +X)"),
    ]
    print(json.dumps([str(o.relative_to(ROOT)) for o in outs]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
