"""Render / inspect the offline MuJoCo scene. Never accesses real devices."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
OUT=HERE/'renders'
OUT.mkdir(exist_ok=True)

def load():
    m=mujoco.MjModel.from_xml_path(str(HERE/'scene.xml'))
    d=mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m,d,0)
    for a in range(m.nu):
        jid=m.actuator_trnid[a,0]; d.ctrl[a]=d.qpos[m.jnt_qposadr[jid]]
    mujoco.mj_forward(m,d)
    return m,d

def contacts(m,d):
    return [{'a':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom1)),
             'b':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom2)),
             'distance_m':float(c.dist)} for c in d.contact[:d.ncon]]

def label(a,title):
    im=Image.fromarray(a)
    draw=ImageDraw.Draw(im)
    f=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    draw.rectangle((0,0,im.width,74),fill=(20,29,40))
    draw.text((22,12),title,font=f,fill='white')
    manifest=json.loads((HERE/'scene_manifest.json').read_text(encoding='utf-8'))
    note='SUPERSEDED SHAPE | Symmetric replacement pending | Fit / strength unverified' if manifest.get('superseded_by_symmetry_request') else 'CAD CANDIDATE | Fit / strength under review | Gripper fixed | No hardware / policy'
    draw.text((22,43),note,font=small,fill=(255,194,99))
    return im

def main():
    p=argparse.ArgumentParser(); p.add_argument('--viewer',action='store_true'); p.add_argument('--video',action='store_true'); args=p.parse_args()
    m,d=load()
    if args.viewer:
        from mujoco import viewer
        holder={}
        def key(k):
            v=holder.get('viewer')
            if v is None: return
            with v.lock():
                if k==ord('1'):
                    v.cam.type=mujoco.mjtCamera.mjCAMERA_FREE
                    v.cam.lookat[:]=[.45,.30,.30]; v.cam.distance=1.85
                    v.cam.azimuth=125; v.cam.elevation=-27
                elif k in [ord('2'),ord('3'),ord('4')]:
                    name={ord('2'):'zed_left',ord('3'):'follower_left_wrist',ord('4'):'follower_right_wrist'}[k]
                    v.cam.type=mujoco.mjtCamera.mjCAMERA_FIXED
                    v.cam.fixedcamid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,name)
                elif k==ord('0'): mujoco.mj_resetDataKeyframe(m,d,0)
        with viewer.launch_passive(m,d,key_callback=key) as v:
            holder['viewer']=v; key(ord('1'))
            while v.is_running():
                # Static inspection: no gravity settling or motion until explicitly
                # selected by a future interactive mode. GUI is geometry inspection.
                mujoco.mj_forward(m,d); v.sync(); time.sleep(.03)
        return
    initial=contacts(m,d)
    renderer=mujoco.Renderer(m,height=900,width=1440)
    manifest=json.loads((HERE/'scene_manifest.json').read_text(encoding='utf-8'))
    desk=manifest['analytic_support']['nominal_desk_width_depth_thickness_mm']
    views=[('overview','Two followers | compact camera stand on the existing desk'),('front','Front view | OEM bases retained, no printed platform'),('top',f'Top view | desk depth {desk[1]:g} mm; width {desk[0]:g} mm provisional'),('mount_close','ZED Mini | screw-free camera cradle candidate'),('support_close','Compact stand | frozen parts, measured rear-edge placement'),('support_front','Stand front | camera, post and clamp alignment'),('support_side','Stand side | camera offset and support geometry'),('clamp_close',f'Rear-edge camera clamp | reported desk thickness {desk[2]:g} mm'),('zed_left','ZED left eye | assumed FOV'),('follower_left_wrist','Left wrist camera | uncalibrated optical pose'),('follower_right_wrist','Right wrist camera | uncalibrated optical pose')]
    for name,title in views:
        renderer.update_scene(d,camera=name)
        label(renderer.render(),title).save(OUT/f'{name}.png')
    base=d.qpos.copy(); ctrl=d.ctrl.copy(); max_err=0
    for _ in range(500):
        mujoco.mj_step(m,d)
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()): raise RuntimeError('Non-finite simulation')
    for a in range(m.nu):
        jid=m.actuator_trnid[a,0]; max_err=max(max_err,abs(float(d.qpos[m.jnt_qposadr[jid]]-ctrl[a])))
    report={'mujoco':mujoco.__version__,'scene_sha256':hashlib.sha256((HERE/'scene.xml').read_bytes()).hexdigest(),
        'nq':m.nq,'nv':m.nv,'actuators':m.nu,'cameras':m.ncam,
        'physics_steps':500,'elapsed_sim_s':float(d.time),'finite':bool(np.isfinite(d.qpos).all()),
        'max_hold_error_mixed_rad_m':max_err,'initial_contacts':initial,'settled_contacts':contacts(m,d),
        'scope':'Engine compilation, rendering and finite stepping only; official link geometry and frozen CAD are visual-only. Uncalibrated masses/actuators do not validate robot dynamics, collisions or structural safety.'}
    (OUT/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if args.video:
        import imageio.v2 as imageio
        mujoco.mj_resetDataKeyframe(m,d,0); d.ctrl[:]=ctrl; mujoco.mj_forward(m,d)
        cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:]=[desk[0]/2000,desk[1]/2000,.29]; cam.distance=2.1; cam.elevation=-27
        with imageio.get_writer(OUT/'workcell_orbit.mp4',fps=24,codec='libx264',quality=8,macro_block_size=2) as writer:
            for i in range(240):
                cam.azimuth=-85+i*360/240
                renderer.update_scene(d,camera=cam)
                writer.append_data(np.array(label(renderer.render(),'MuJoCo workcell | nominal geometry / orbit preview')))
    renderer.close()

if __name__=='__main__': main()
