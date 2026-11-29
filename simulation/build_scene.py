"""Build an offline MuJoCo layout. No serial, robot, camera or policy imports.

CAD dimensions are millimetres, MJCF dimensions metres. Official robot meshes
provide layout geometry; uncalibrated drives and fixed jaws do not model tasks.
"""
from pathlib import Path
import json
import hashlib
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'simulation'
ASSETS = OUT / 'assets'
ASSETS.mkdir(exist_ok=True)


def s(v):
    return ' '.join(f'{x:.12g}' for x in v) if isinstance(v, (list,tuple,np.ndarray)) else str(v)

def el(parent, tag, **kw):
    return ET.SubElement(parent, tag, {k:s(v) for k,v in kw.items()})

def camera(parent, name, pos, target, fovy=55):
    z = np.array(pos)-np.array(target); z=z/np.linalg.norm(z)
    x = np.cross([0,0,1],z)
    if np.linalg.norm(x)<1e-6: x=np.array([1.,0,0])
    x=x/np.linalg.norm(x); y=np.cross(z,x)
    return el(parent,'camera',name=name,pos=pos,xyaxes=[*x,*y],fovy=fovy)

def instance_point(entry,local_mm):
    """Same X then Y then Z convention as the published CAD manifest."""
    r,p,y=np.radians(entry['rotation_deg_xyz'])
    rx=np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]])
    ry=np.array([[np.cos(p),0,np.sin(p)],[0,1,0],[-np.sin(p),0,np.cos(p)]])
    rz=np.array([[np.cos(y),-np.sin(y),0],[np.sin(y),np.cos(y),0],[0,0,1]])
    return (rz@ry@rx@np.asarray(local_mm)+entry['translation_mm'])*.001

def build_legacy_platform():
    from cad_assembly import load as load_cad, add as add_cad
    from official_robot import quat
    from platform_support import rectangles_from_cad
    snapshot, cad_base, cad_manifest, design = load_cad(ROOT)
    detail=json.loads((cad_base/'cad/detail_parameters.json').read_text())
    parts=json.loads((cad_base/'cad/out/parts_manifest.json').read_text())
    support_rectangles,base_slots,platform_height=rectangles_from_cad(design,detail)
    desk_thickness=float(detail.get('desk_edge_clamp',{}).get('desk_thickness_nominal',50))*.001
    if not np.isfinite(desk_thickness) or not 0<desk_thickness<.2:
        raise ValueError('Invalid nominal desk thickness')
    round_label=snapshot.get('source_round','unknown')
    root=ET.Element('mujoco',model=f'NexArm workcell - CAD round {round_label} candidate')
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
    el(world,'geom',name='existing_desk',type='box',pos=[.45,.34,-desk_thickness/2],size=[.60,.34,desk_thickness/2],rgba=[.26,.31,.36,1])
    for x in [-.10,1.00]:
        for y in [.04,.63]: el(world,'geom',type='box',pos=[x,y,(-.8-desk_thickness)/2],size=[.025,.025,(.8-desk_thickness)/2],rgba=[.16,.19,.22,1])
    if [design['bench'][k] for k in ['width','depth','nominal_height']] != [900,600,30]:
        raise ValueError('Update analytic table/contact geometry before changing the platform size')
    inventory, skipped_cad = add_cad(el,world,asset,ASSETS,cad_base,cad_manifest)
    # Broad analytic table support only. The two front cut-outs remain open.
    # Robot and imported CAD meshes intentionally have contact disabled.
    for i,rectangle in enumerate(support_rectangles):
        x0,x1,y0,y1=np.asarray(rectangle)*.001
        el(world,'geom',name=f'platform_collision_{i}',type='box',
           pos=[(x0+x1)/2,(y0+y1)/2,platform_height*.0005],size=[(x1-x0)/2,(y1-y0)/2,platform_height*.0005],
           rgba=[.6,.7,.7,0],group=3)
    # Existing clamp hardware is represented only schematically, not manufactured.
    for side in ['left','right']:
        x,y=np.asarray(design['robot_layout'][side+'_base_center_from_front_left'])*.001
        for dx in [-.065,.065]:
            top,bottom=.017,-desk_thickness-.022
            for pos,size in [([x+dx,-.009,(top+bottom)/2],[.008,.008,(top-bottom)/2]),
                             ([x+dx,.02,-desk_thickness-.014],[.008,.03,.008]),
                             ([x+dx,.02,.011],[.008,.03,.006])]:
                el(world,'geom',type='box',pos=pos,size=size,rgba=[.12,.14,.17,1],contype=0,conaffinity=0)
            el(world,'geom',type='cylinder',pos=[x+dx,.036,-desk_thickness-.007],size=[.004,.007],rgba=[.6,.65,.67,1],contype=0,conaffinity=0)
    camera_entry=next(e for e in cad_manifest['instances'] if e['part']=='camera_envelope_nominal')
    zed=el(world,'body',name='zed_optics_nominal',
           pos=np.asarray(camera_entry['translation_mm'])*.001,
           quat=quat(np.radians(camera_entry['rotation_deg_xyz'])))
    # CAD envelope origin is bottom-centre; optical location remains assumed.
    for name,x in [('zed_left',-.0315),('zed_right',.0315)]:
        el(zed,'geom',type='cylinder',pos=[x,-.017,.01325],euler=[90,0,0],size=[.009,.002],rgba=[.06,.32,.44,1],contype=0,conaffinity=0)
        el(zed,'camera',name=name,pos=[x,-.021,.01325],xyaxes=[-1,0,0,0,0,1],fovy=60)
    usb=next(e for e in cad_manifest['instances'] if e['part']=='usb_plug_envelope')
    clip=next(e for e in cad_manifest['instances'] if e['part']=='cable_clip')
    usb_part=parts[usb['part']]
    end=np.asarray(usb_part['bbox_min'])+np.asarray(usb_part['bbox_mm'])*[1,.5,.5]
    cable_start=instance_point(usb,end)
    clip_height=parts[clip['part']]['bbox_min'][2]+parts[clip['part']]['bbox_mm'][2]-(detail['cable_clip']['cable_diameter']+2*detail['cable_clip']['wall'])/2+.01
    clip_in=instance_point(clip,[-detail['cable_clip']['length_x']/2-8,0,clip_height])
    clip_out=instance_point(clip,[detail['cable_clip']['length_x']/2+8,0,clip_height])
    gantry_y=float(design['camera_gantry']['gantry_y'])*.001
    cable_route=[cable_start,cable_start+[.025,.025,.025],
        [clip_in[0]-.03,gantry_y+.06,cable_start[2]+.025],clip_in,clip_out,
        [.87,gantry_y+.025,clip_out[2]],[.87,gantry_y+.025,.08]]
    for a,b in zip(cable_route,cable_route[1:]):
        el(world,'geom',type='capsule',fromto=[*a,*b],size=.0025,rgba=[.1,.11,.12,1],contype=0,conaffinity=0)
    actuator=el(root,'actuator')
    pose=[]; robot_names=[]
    from official_robot import add_robot
    official=[]
    base_centers=[]
    # Source base_link control-panel face points along local -X. Both fixed
    # cases face the operator (-Y) at +90 deg yaw. Inward arm poses come from
    # joint1 (source axis -Z), not from rotating the bolted control boxes.
    for side,joint1_deg in [('left',55),('right',-55)]:
        prefix='follower_'+side
        plate=next(e for e in cad_manifest['instances'] if e['instance']=='baseplate_'+side)
        if plate['rotation_deg_xyz'] != [0,0,0]:
            raise ValueError('Re-evaluate robot attachment for a rotated baseplate')
        x,y,z=np.asarray(plate['translation_mm'],float)*.001
        part=parts[plate['part']]
        z+=(part['bbox_min'][2]+part['bbox_mm'][2])*.001
        base_centers.append(plate['translation_mm'][:2])
        official.append(add_robot(el,world,asset,actuator,pose,ROOT,ASSETS,prefix,x,y,z,90,False,initial_joint1_deg=joint1_deg))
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
    camera(world,'mount_close',[.8,-.05,1.0],instance_point(camera_entry,[0,0,13.25]),38)
    camera(world,'support_close',[-.18,.16,.47],[.06,gantry_y,.17],47)
    camera(world,'clamp_close',[.64,-.33,.16],[.45,.02,-.012],42)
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
        'gantry':f"{cad_manifest['instance_count']}-instance source CAD assembly imported; {len(skipped_cad)} base-link envelopes replaced by official robot meshes",
        'zed_mount':'CAD cradle, retention bar, angle block, pins and soft pads; print-fit and strength unverified',
        'hardware_access':False,'policy_connected':False,'training_environment_validated':False,
        'candidate_status':f'Frozen CAD round {round_label} candidate; no fit/load approval. Consult commit-matched independent reports in review/.',
        'collision_scope':'analytic desk, platform and task blocks only; imported robot/CAD meshes visual only; no robot collision or strength validation',
        'supported_on_existing_desk':True, 'cad_snapshot':snapshot, 'skipped_cad_instances':skipped_cad, 'unresolved_cad_interfaces':cad_manifest['unresolved_interfaces']}
    report['analytic_support']={'source':'frozen CAD detail/design parameters, not physical measurements',
        'base_slots_xy_mm':base_slots,'platform_rectangles_xy_mm':support_rectangles,
        'nominal_desk_thickness_mm':desk_thickness*1000,
        'scope':'broad tabletop support for props only; no clamp/CAD/robot collision or load certification'}
    report['cable_route']={'points_m':[list(p) for p in cable_route],
        'scope':'illustrative polyline through nominal USB stub and clip; bend radius, clearance and flexible dynamics unvalidated'}
    report['matching_cad_reviews']=[]
    assembly_hash=snapshot['files_sha256']['cad/out/assembly_manifest.json']
    for path in sorted((ROOT/'review').glob('supervisor_formal_round_*.json')):
        review=json.loads(path.read_text(encoding='utf-8'))
        if review.get('reviewed_baseline',{}).get('key_sha256',{}).get('cad/out/assembly_manifest.json')==assembly_hash:
            report['matching_cad_reviews'].append({'path':str(path.relative_to(ROOT)),
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'verdict':review['verdict'],
                'finding_ids':[f['id'] for f in review['findings']]})
    report['user_layout_update']={'reference':'user photo 2026-11-28; two followers at the operator-side front edge', 'leaders_in_simulation':False, 'base_centers_mm':base_centers, 'spacing_mm':float(np.linalg.norm(np.subtract(*base_centers))), 'dimensions':'provisional; not reconstructed from perspective image', 'clamps':'schematic C-clamps, geometry and strength unverified', 'zed_optical_pitch_down_deg':camera_entry['rotation_deg_xyz'][0]}
    report['user_layout_update'].update({
        'measurement_source':'references/user_measurements/measurements.json',
        'base_outer_length_mm_range':[170,180], 'base_outer_width_mm_approx':120,
        'orientation':'baseplate long side parallel to front edge; both fixed control panels toward operator (-Y)',
        'fixed_base_yaw_deg':90, 'initial_joint1_deg':{'left':55,'right':-55},
        'base_mesh_axis_evidence':'simulation/renders/base_axes_inspection.png',
        'reference_baseplate':'official 168 x 120 x 5 mm STEP retained unscaled; exact physical-part match unconfirmed',
        'current_cad_keepout_mm':detail['tile']['cutout'].get('design_keepout_xy',detail['tile']['cutout'].get('baseplate_footprint_xy')),
        'current_clearance_each_side_mm':detail['tile']['cutout']['clearance'],
        'gantry_y_mm':gantry_y*1000,
        'fit_status':'180 x 120 mm provisional envelope plus 3 mm per side applied; physical fit remains unverified'
    })
    (OUT/'scene_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Built {OUT / "scene.xml"}')

def build():
    from build_compact_scene import build as build_compact
    build_compact()


if __name__=='__main__': build()
