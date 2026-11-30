"""Conservative static separation and two-eye projection check; no device I/O.

A positive world-X gap between complete arm vertex bounds separates every
triangle of the two displayed meshes. A nonpositive gap is inconclusive about
actual mesh penetration, but fails this deliberately separated display layout.
This is not a swept collision test or a hardware clearance measurement.
"""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from preview import load
from check_robot_framing import mesh_world

HERE = Path(__file__).resolve().parent


def main():
    model, data = load()
    vertices = {}
    names = {}
    for side in ('left', 'right'):
        ids = [g for g in range(model.ngeom)
               if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '')
               .startswith('follower_' + side + '_')]
        if not ids:
            raise RuntimeError('Missing follower geometry: ' + side)
        names[side] = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ids]
        vertices[side] = np.concatenate([mesh_world(model, data, g) for g in ids])
        if not np.isfinite(vertices[side]).all():
            raise RuntimeError('Nonfinite mesh vertex')
    gap = float(vertices['right'][:, 0].min() - vertices['left'][:, 0].max())
    report = {
        'scene_sha256': hashlib.sha256((HERE/'scene.xml').read_bytes()).hexdigest(),
        'pose': json.loads((HERE/'layout_options.json').read_text(encoding='utf-8')),
        'method': 'Complete transformed mesh vertex bounds; positive world-X separating slab and disjoint horizontal image bounds.',
        'scope': 'Saved pose only. Covers both displayed official arm meshes including fixed jaws/camera link, not cables, exact photographed wrist hardware, self-collision, swept motion, calibration or structural safety.',
        'geometry_names': names,
        'world_x_gap_mm': gap * 1000,
        'world_x_bounds_mm': {s: [float(v[:, 0].min()*1000), float(v[:, 0].max()*1000)] for s, v in vertices.items()},
        'eyes': {},
    }
    for eye in ('zed_left', 'zed_right'):
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, eye)
        if cam < 0:
            raise RuntimeError('Missing camera: ' + eye)
        focal = 600 / (2*np.tan(np.radians(model.cam_fovy[cam])/2))
        bounds = {}
        in_frame = True
        for side, points in vertices.items():
            local = (points-data.cam_xpos[cam]) @ data.cam_xmat[cam].reshape(3, 3)
            depth = -local[:, 2]
            if np.any(depth <= 0):
                raise RuntimeError('Geometry behind camera')
            xy = np.column_stack((480+focal*local[:, 0]/depth, 300-focal*local[:, 1]/depth))
            low, high = xy.min(axis=0), xy.max(axis=0)
            in_frame &= bool(np.all(low >= 0) and np.all(high < [960, 600]))
            bounds[side] = {'min_xy': low.tolist(), 'max_xy': high.tolist()}
        ordered = sorted(bounds.values(), key=lambda b: b['min_xy'][0])
        image_gap = ordered[1]['min_xy'][0] - ordered[0]['max_xy'][0]
        report['eyes'][eye] = {'image_size': [960, 600], 'bounds': bounds,
                               'horizontal_gap_px': image_gap, 'all_vertices_in_frame': in_frame}
    report['passed'] = bool(gap > 0 and all(e['horizontal_gap_px'] > 0 and e['all_vertices_in_frame'] for e in report['eyes'].values()))
    (HERE/'renders/robot_separation_check.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'passed': report['passed'], 'world_x_gap_mm': gap*1000,
                      'eye_gaps_px': {n: e['horizontal_gap_px'] for n, e in report['eyes'].items()}}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
