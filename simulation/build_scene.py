"""Build an offline MuJoCo layout. No serial, robot, camera or policy imports.

CAD dimensions are millimetres, MJCF dimensions metres. Official robot meshes
provide layout geometry; uncalibrated drives and fixed jaws do not model tasks.
"""
from pathlib import Path
import json
import math
import hashlib
import shutil
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'simulation'
ASSETS = OUT / 'assets'
ASSETS.mkdir(exist_ok=True)


def s(v):
    return ' '.join(f'{x:.8g}' for x in v) if isinstance(v, (list,tuple,np.ndarray)) else str(v)

def el(parent, tag, **kw):
    return ET.SubElement(parent, tag, {k:s(v) for k,v in kw.items()})

def camera(parent, name, pos, target, fovy=55):
    z = np.array(pos)-np.array(target); z=z/np.linalg.norm(z)
    x = np.cross([0,0,1],z)
    if np.linalg.norm(x)<1e-6: x=np.array([1.,0,0])
    x=x/np.linalg.norm(x); y=np.cross(z,x)
    return el(parent,'camera',name=name,pos=pos,xyaxes=[*x,*y],fovy=fovy)

def build():
    root=ET.Element('mujoco',model='NexArm experimental workcell - nominal layout')
    el(root,'compiler',angle='degree',meshdir='assets',autolimits='true')
    el(root,'option',timestep=.002,gravity=[0,0,-9.81],integrator='implicitfast')
    visual=el(root,'visual'); el(visual,'global',offwidth=1600,offheight=1000)
    el(visual,'quality',shadowsize=4096); el(visual,'headlight',diffuse=[.4,.4,.4],ambient=[.25,.25,.25],specular=[.15,.15,.15])
    el(visual,'map',znear=.01,zfar=20)
    defaults=el(root,'default'); el(defaults,'geom',friction=[.8,.02,.002],condim=3)
    el(defaults,'joint',damping=2,armature=.02)
    asset=el(root,'asset'); el(asset,'texture',name='floor_tex',type='2d',builtin='checker',rgb1=[.14,.18,.23],rgb2=[.18,.22,.28],width=512,height=512)
    el(asset,'texture',type='skybox',builtin='gradient',rgb1=[.16,.22,.29],rgb2=[.04,.07,.1],width=512,height=3072)
    el(asset,'material',name='floor',texture='floor_tex',texrepeat=[4,4],reflectance=.1)
    world=el(root,'worldbody'); el(world,'light',pos=[-.5,-.4,3],dir=[.3,.2,-1],diffuse=[.6,.6,.6],castshadow='true')
    el(world,'light',pos=[1.5,1,2.2],dir=[-.5,-.4,-1],diffuse=[.5,.55,.65],castshadow='false')
    el(world,'geom',name='floor',type='plane',pos=[0,0,-.80],size=[3,3,.1],material='floor')
    el(world,'geom',name='existing_desk',type='box',pos=[.45,.34,-.025],size=[.60,.34,.025],rgba=[.26,.31,.36,1])
    for x in [-.10,1.00]:
        for y in [.04,.63]: el(world,'geom',type='box',pos=[x,y,-.42],size=[.025,.025,.38],rgba=[.16,.19,.22,1])
    from cad_assembly import load as load_cad, add as add_cad
    from official_robot import quat
    snapshot, cad_base, cad_manifest, design = load_cad(ROOT)
    inventory, skipped_cad = add_cad(el,world,asset,ASSETS,cad_base,cad_manifest)
    # Broad analytic table support only. The two front cut-outs remain open.
    # Robot and imported CAD meshes intentionally have contact disabled.
    for name,x0,x1,y0,y1 in [('back',0,.9,.138,.6),('front_left',0,.063,0,.138),
                             ('front_center',.237,.663,0,.138),('front_right',.837,.9,0,.138)]:
        el(world,'geom',name='platform_collision_'+name,type='box',
           pos=[(x0+x1)/2,(y0+y1)/2,.015],size=[(x1-x0)/2,(y1-y0)/2,.015],
           rgba=[.6,.7,.7,0],group=3)
    # Existing clamp hardware is represented only schematically, not manufactured.
    for side in ['left','right']:
        x,y=np.asarray(design['robot_layout'][side+'_base_center_from_front_left'])*.001
        for dx in [-.065,.065]:
            for pos,size in [([x+dx,-.009,-.024],[.008,.008,.038]),
                             ([x+dx,.02,-.057],[.008,.03,.008]),
                             ([x+dx,.02,.007],[.008,.03,.006])]:
                el(world,'geom',type='box',pos=pos,size=size,rgba=[.12,.14,.17,1],contype=0,conaffinity=0)
            el(world,'geom',type='cylinder',pos=[x+dx,.036,-.045],size=[.004,.018],rgba=[.6,.65,.67,1],contype=0,conaffinity=0)
    camera_entry=next(e for e in cad_manifest['instances'] if e['part']=='camera_envelope_nominal')
    zed=el(world,'body',name='zed_optics_nominal',
           pos=np.asarray(camera_entry['translation_mm'])*.001,
           quat=quat(np.radians(camera_entry['rotation_deg_xyz'])))
    # CAD envelope origin is bottom-centre; optical location remains assumed.
    for name,x in [('zed_left',-.0315),('zed_right',.0315)]:
        el(zed,'geom',type='cylinder',pos=[x,-.017,.01325],euler=[90,0,0],size=[.009,.002],rgba=[.06,.32,.44,1],contype=0,conaffinity=0)
        el(zed,'camera',name=name,pos=[x,-.021,.01325],xyaxes=[-1,0,0,0,0,1],fovy=60)
    for a,b in [([.53,.48,.65],[.57,.51,.61]),([.57,.51,.61],[.84,.51,.61]),([.84,.51,.61],[.87,.51,.08])]:
        el(world,'geom',type='capsule',fromto=[*a,*b],size=.0025,rgba=[.1,.11,.12,1],contype=0,conaffinity=0)
    actuator=el(root,'actuator')
    pose=[]; robot_names=[]
    from official_robot import add_robot
    official=[]
    for prefix,x,y,z,yaw,leader in [
        ('follower_left',.15,.075,.005,35,False),
        ('follower_right',.75,.075,.005,145,False)]:
        official.append(add_robot(el,world,asset,actuator,pose,ROOT,ASSETS,prefix,x,y,z,yaw,leader))
        robot_names.append(prefix)
    # Task props are independent free rigid bodies; no scripted grasp or policy.
    for i,(x,y,c) in enumerate([(.39,.30,[.94,.31,.23,1]),(.48,.27,[.96,.71,.22,1]),(.56,.33,[.24,.68,.48,1])]):
        b=el(world,'body',name=f'block_{i}',pos=[x,y,.054]); el(b,'freejoint'); pose.extend([x,y,.054,1,0,0,0])
        el(b,'geom',type='box',size=[.021,.021,.021],rgba=c,mass=.04)
    for x in [.29,.62]:
        el(world,'geom',type='box',pos=[x,.39,.032],size=[.07,.065,.002],rgba=[.18,.26,.32,1],contype=0,conaffinity=0)
    camera(world,'overview',[1.65,-1.6,1.45],[.45,.15,.25],45)
    camera(world,'front',[.45,-1.9,1.05],[.45,.24,.29],44)
    camera(world,'top',[.45,.25,2.2],[.45,.25,0],48)
    camera(world,'mount_close',[.8,-.05,1.0],[.45,.48,.68],38)
    key=el(root,'keyframe'); el(key,'key',name='layout',qpos=pose)
    ET.indent(root,space='  ')
    ET.ElementTree(root).write(OUT/'scene.xml',encoding='utf-8',xml_declaration=True)
    report={'status':'nominal layout in MuJoCo with official robot meshes; not a validated digital twin',
        'units':'metres / radians at runtime; CAD in mm scaled by .001',
        'robot_geometry':official,
        'source_layout':snapshot['path']+'/cad/out/assembly_manifest.json', 'robot_instances':robot_names,
        'cameras':['zed_left','zed_right','follower_left_wrist','follower_right_wrist'],
        'fov':'nominal, uncalibrated; stereo camera pair not a depth sensor simulation',
        'cad_imports':inventory,
        'gantry':'162-instance source CAD assembly imported; 2 base-link envelopes replaced by official robot meshes',
        'zed_mount':'CAD cradle, retention bar, angle block, pins and soft pads; print-fit and strength unverified',
        'hardware_access':False,'policy_connected':False,'training_environment_validated':False,
        'collision_scope':'analytic desk, platform and task blocks only; imported robot/CAD meshes visual only; no robot collision or strength validation',
        'supported_on_existing_desk':True, 'cad_snapshot':snapshot, 'skipped_cad_instances':skipped_cad, 'unresolved_cad_interfaces':cad_manifest['unresolved_interfaces']}
    report['user_layout_update']={'reference':'user photo 2026-11-28; two followers at the operator-side front edge', 'leaders_in_simulation':False, 'base_centers_mm':[[150,75],[750,75]], 'spacing_mm':600, 'dimensions':'provisional; not reconstructed from perspective image', 'clamps':'schematic C-clamps, geometry and strength unverified', 'zed_optical_pitch_down_deg':70}
    (OUT/'scene_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Built {OUT / "scene.xml"}')

if __name__=='__main__': build()
