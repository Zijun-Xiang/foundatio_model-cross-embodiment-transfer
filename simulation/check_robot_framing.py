"""Project actual mesh vertices and measure robot/base visibility in both eyes."""
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from preview import load

HERE=Path(__file__).resolve().parent


def mesh_world(model, data, geom_id):
    mesh_id=int(model.geom_dataid[geom_id])
    if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH or mesh_id < 0:
        raise ValueError('Expected a mesh geometry')
    start=int(model.mesh_vertadr[mesh_id]); count=int(model.mesh_vertnum[mesh_id])
    local=model.mesh_vert[start:start+count].astype(float)
    return local@data.geom_xmat[geom_id].reshape(3,3).T+data.geom_xpos[geom_id]


def check():
    model,data=load()
    # Multisample color blending can turn boundary pixels into another valid
    # object ID. Use a single sample for quantitative segmentation masks.
    model.vis.quality.offsamples=0
    width,height=960,600
    groups={}
    for side in ['left','right']:
        groups['arm_'+side]=[g for g in range(model.ngeom) if (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g) or '').startswith('follower_'+side+'_')]
        groups['baseplate_'+side]=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'official_baseplate_'+side)]
    if any(not ids or -1 in ids for ids in groups.values()):
        raise ValueError('Missing arm/base geometry')
    scene=json.loads((HERE/'scene_manifest.json').read_text(encoding='utf-8'))
    report={'scene_sha256':hashlib.sha256((HERE/'scene.xml').read_bytes()).hexdigest(),
            'pitch_down_deg':scene['optics']['zed_pitch_down_deg'],
            'image_width_height':[width,height],
            'scope':'Actual mesh vertices at the saved nominal pose plus rendered visible masks. Full frustum containment is not visibility of every surface, a motion envelope, or a calibrated real-camera guarantee.',
            'eyes':{}}
    renderer=mujoco.Renderer(model,width=width,height=height)
    renderer.enable_segmentation_rendering()
    try:
        for cam_name in ['zed_left','zed_right']:
            cam=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,cam_name)
            renderer.update_scene(data,camera=cam_name)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=0
            seg=renderer.render().copy()
            f=height/(2*np.tan(np.radians(model.cam_fovy[cam])/2))
            measured={}
            for name, ids in groups.items():
                vertices=np.concatenate([mesh_world(model,data,g) for g in ids])
                local=(vertices-data.cam_xpos[cam])@data.cam_xmat[cam].reshape(3,3)
                distance=-local[:,2]
                pix=np.column_stack((width/2+f*local[:,0]/distance,height/2-f*local[:,1]/distance))
                inside=(distance>0)&(pix[:,0]>=0)&(pix[:,0]<width)&(pix[:,1]>=0)&(pix[:,1]<height)
                visible=np.isin(seg[:,:,0],ids)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                yy,xx=np.where(visible)
                measured[name]={'mesh_vertices':len(vertices),'outside_frustum_vertices':int((~inside).sum()),
                                'fully_inside_nominal_frame':bool(inside.all()),
                                'projected_bbox_xyxy':[float(pix[:,0].min()),float(pix[:,1].min()),float(pix[:,0].max()),float(pix[:,1].max())],
                                'visible_pixels':int(visible.sum()),
                                'visible_bbox_xyxy':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())] if len(xx) else None}
            report['eyes'][cam_name]=measured
        report['all_robot_base_meshes_in_both_frames']=all(g['fully_inside_nominal_frame'] and g['visible_pixels']>0 for eye in report['eyes'].values() for g in eye.values())
    finally:
        renderer.close()
    (HERE/'renders/robot_framing_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    check()
