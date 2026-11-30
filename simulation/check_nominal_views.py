"""Measure static RGB visibility in the saved scene, using uncalibrated optics.

For each ZED eye, compare rendered object-ID masks with and without the CAD
stand. This answers whether the displayed stand hides the displayed blocks;
it does not establish physical camera coverage, calibration or robot clearance.
"""
from pathlib import Path
import hashlib
import json
import math

import mujoco
import numpy as np

from preview import load

HERE = Path(__file__).resolve().parent


def measure():
    model, data = load()
    model.vis.quality.offsamples = 0
    scene = json.loads((HERE / 'scene_manifest.json').read_text(encoding='utf-8'))
    width, height = 960, 600
    normal = mujoco.MjvOption()
    without_stand = mujoco.MjvOption()
    without_stand.geomgroup[1] = 0
    block_geoms = {}
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ''
        if name.startswith('block_'):
            block_geoms[name] = geom_id
    if len(block_geoms) != 3:
        raise ValueError('Expected the three nominal task blocks in this layout')
    stand_ids = [i for i in range(model.ngeom) if int(model.geom_group[i]) == 1]
    report = {
        'scene_sha256': hashlib.sha256((HERE / 'scene.xml').read_bytes()).hexdigest(),
        'cad_snapshot': scene['cad_snapshot']['path'],
        'image_width_height': [width, height],
        'pose': 'saved initial layout, not a motion sweep',
        'method': 'rendered object-ID masks; counterfactual removes only visual CAD group 1',
        'limits': 'Nominal camera pose/FOV and task blocks only. No actual camera stream, lens distortion, photometry, calibration, dynamic collision or task success validated.',
        'eyes': {},
    }
    renderer = mujoco.Renderer(model, width=width, height=height)
    try:
        renderer.enable_segmentation_rendering()
        for camera_name in ['zed_left', 'zed_right']:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
            renderer.update_scene(data, camera=camera_name, scene_option=normal)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            installed = renderer.render().copy()
            renderer.update_scene(data, camera=camera_name, scene_option=without_stand)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            removed = renderer.render().copy()
            is_geom = int(mujoco.mjtObj.mjOBJ_GEOM)
            measured = {}
            for name, geom_id in block_geoms.items():
                visible = (installed[:, :, 0] == geom_id) & (installed[:, :, 1] == is_geom)
                reference = (removed[:, :, 0] == geom_id) & (removed[:, :, 1] == is_geom)
                obscured = reference & ~visible
                y, x = np.where(visible)
                measured[name] = {
                    'visible_pixels': int(visible.sum()),
                    'pixels_without_stand': int(reference.sum()),
                    'pixels_hidden_by_CAD': int(obscured.sum()),
                    'hidden_fraction_of_reference': float(obscured.sum()/reference.sum()) if reference.any() else None,
                    'visible_bbox_xyxy': [int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(x) else None,
                }
            fovy = float(model.cam_fovy[cam_id])
            stand_mask = np.isin(installed[:, :, 0], stand_ids) & (installed[:, :, 1] == is_geom)
            report['eyes'][camera_name] = {
                'assumed_vertical_fov_deg': fovy,
                'horizontal_fov_for_render_aspect_deg': math.degrees(2*math.atan(width/height*math.tan(math.radians(fovy)/2))),
                'CAD_visible_pixels': int(stand_mask.sum()),
                'CAD_fraction_of_image': float(stand_mask.mean()),
                'blocks': measured,
            }
    finally:
        renderer.close()
    path = HERE / 'renders/nominal_view_check.json'
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    measure()
