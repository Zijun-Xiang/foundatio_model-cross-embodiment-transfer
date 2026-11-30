"""Distinguish base framing from occlusion at the current saved pose."""
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from preview import load, label

HERE=Path(__file__).resolve().parent


def main():
    m,d=load(); m.vis.quality.offsamples=0
    names=[f'official_baseplate_{s}' for s in ['left','right']]+[f'follower_{s}_base_link_visual' for s in ['left','right']]
    ids={n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n) for n in names}
    if any(g<0 for g in ids.values()): raise ValueError('Missing base geometry')
    original=m.geom_group.copy()
    renderer=mujoco.Renderer(m,width=960,height=600)
    renderer.enable_segmentation_rendering()
    report={'scene_sha256':hashlib.sha256((HERE/'scene.xml').read_bytes()).hexdigest(),
            'method':'Single-sample object masks. Each target compared with the same camera and pose while every other geometry is hidden.',
            'limits':'Occlusion includes the robot mounted on its own baseplate; the whole plate cannot be visually exposed with the robot attached. Not a stability/collision check.',
            'eyes':{}}
    try:
        for cam in ['zed_left','zed_right']:
            m.geom_group[:]=original
            renderer.update_scene(d,camera=cam)
            installed=renderer.render().copy()
            eye={}
            for n,g in ids.items():
                m.geom_group[:]=5; m.geom_group[g]=0
                option=mujoco.MjvOption();option.geomgroup[:]=0;option.geomgroup[0]=1
                renderer.update_scene(d,camera=cam,scene_option=option)
                reference=renderer.render().copy()
                visible=(installed[:,:,0]==g)&(installed[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                alone=(reference[:,:,0]==g)&(reference[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                eye[n]={'visible_pixels':int(visible.sum()),'pixels_without_other_geometry':int(alone.sum()),
                        'visible_fraction_of_isolated_projection':float(visible.sum()/alone.sum()) if alone.any() else None}
            report['eyes'][cam]=eye
        m.geom_group[:]=original
        renderer.disable_segmentation_rendering()
        for n,g in ids.items():
            m.geom_rgba[g]=[.05,.85,1,1] if n.startswith('official_') else [1,.48,.10,1]
        renderer.update_scene(d,camera='zed_left')
        label(renderer.render(),'37 cm spacing | cyan: plates; orange: fixed bases').save(HERE/'renders/base_visibility_debug.png')
    finally:
        renderer.close()
    (HERE/'renders/base_visibility_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
