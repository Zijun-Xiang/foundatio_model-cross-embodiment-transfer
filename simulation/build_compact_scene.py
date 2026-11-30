"""Import the camera-only CAD candidate alongside two official follower models.

The desk supports task props. CAD and robots are visual geometry, not certified
collision/strength models. No device, training or policy code is called here.
"""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
import numpy as np
from build_scene import ROOT, OUT, ASSETS, el, camera, instance_point
from cad_assembly import load as load_cad, add as add_cad
from official_robot import add_robot, quat


def build(pitch=None):
    snapshot, cad_base, manifest, cfg = load_cad(ROOT)
    options=json.loads((ROOT/'simulation/layout_options.json').read_text(encoding='utf-8'))
    if pitch is None:
        pitch=options['zed_pitch_down_deg']
    directory = snapshot.get('output_dir')
    if directory != 'cad/camera_stand/out':
        raise ValueError('Freeze a complete compact-camera handoff before rebuilding')
    detail = json.loads((cad_base/'cad/detail_parameters.json').read_text(encoding='utf-8'))
    layout = json.loads((cad_base/'cad/design_parameters.json').read_text(encoding='utf-8'))['robot_layout']
    parts = json.loads((cad_base/directory/'parts_manifest.json').read_text(encoding='utf-8'))
    bom = json.loads((cad_base/directory/'bom.json').read_text(encoding='utf-8'))
    geometry_base = cad_base
    angle_derivation = None
    if pitch is not None and pitch != cfg['camera']['pitch_default_deg']:
        derivation_path = ROOT/'simulation/angle_candidates/provenance.json'
        derivation = json.loads(derivation_path.read_text(encoding='utf-8'))
        if derivation['source_snapshot'] != snapshot['path']:
            raise ValueError('Angle derivation belongs to a different frozen CAD source')
        for name, expected in derivation['files_sha256'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Angle derivation changed: {name}')
        manifest = json.loads((ROOT/derivation['candidates'][str(pitch)]).read_text(encoding='utf-8'))
        parts = json.loads((ROOT/'simulation/angle_candidates/parts_manifest.json').read_text(encoding='utf-8'))
        geometry_base = ROOT
        angle_derivation = {'pitch_deg':pitch, 'provenance':derivation_path.relative_to(ROOT).as_posix(),
                            'provenance_sha256':hashlib.sha256(derivation_path.read_bytes()).hexdigest(),
                            'status':'Actual angle-block geometry derived from frozen source; formal manufacturing default not yet updated'}
    source_desk_mm = [cfg['desk'][k] for k in ['width_x','depth_y','thickness_nominal']]
    measurement_path = ROOT/'references/user_measurements/desk_20261129.json'
    measurement = json.loads(measurement_path.read_text(encoding='utf-8'))
    width_mm = measurement['width_x_mm'] or source_desk_mm[0]
    depth_mm, thickness_mm = measurement['depth_y_mm'], measurement['thickness_mm']
    # Moving the whole stand to a measured rear edge preserves its interfaces.
    # A different desk thickness would require a newly fitted CAD assembly.
    if thickness_mm != source_desk_mm[2]:
        raise ValueError('Measured thickness differs from frozen clamp setup; update CAD before importing')
    delta_mm = np.array([(width_mm-source_desk_mm[0])/2, depth_mm-source_desk_mm[1], 0.0])
    source_transforms = {e['instance']:e['translation_mm'][:] for e in manifest['instances']}
    for entry in manifest['instances']:
        if entry['instance'] != 'desk_nominal_reference':
            entry['translation_mm'] = (np.asarray(entry['translation_mm'])+delta_mm).tolist()
    width, depth, thickness = np.array([width_mm, depth_mm, thickness_mm])*0.001
    spacing_mm=options['follower_base_center_spacing_mm']
    front_y_mm=options['follower_base_y_from_front_edge_provisional_mm']
    for side,sign in [('left',-1),('right',1)]:
        layout[side+'_base_center_from_front_left']=[width_mm/2+sign*spacing_mm/2,front_y_mm]
    if not np.isfinite([width,depth,thickness]).all() or min(width,depth,thickness)<=0:
        raise ValueError('Invalid nominal desk dimensions')
    root=ET.Element('mujoco',model='NexArm two followers and compact ZED stand - candidate')
    el(root,'compiler',angle='degree',meshdir='assets',autolimits='true')
    el(root,'option',timestep=.002,gravity=[0,0,-9.81],integrator='implicitfast')
    visual=el(root,'visual'); el(visual,'global',offwidth=1600,offheight=1000)
    el(visual,'quality',shadowsize=4096)
    el(visual,'headlight',diffuse=[.4,.4,.4],ambient=[.25,.25,.25],specular=[.15,.15,.15])
    el(visual,'map',znear=.01,zfar=20)
    default=el(root,'default'); el(default,'geom',friction=[.8,.02,.002],condim=3)
    el(default,'joint',damping=2,armature=.02)
    asset=el(root,'asset')
    el(asset,'texture',name='floor_tex',type='2d',builtin='checker',rgb1=[.14,.18,.23],rgb2=[.18,.22,.28],width=512,height=512)
    el(asset,'texture',type='skybox',builtin='gradient',rgb1=[.16,.22,.29],rgb2=[.04,.07,.1],width=512,height=3072)
    el(asset,'material',name='floor',texture='floor_tex',texrepeat=[4,4],reflectance=.1)
    world=el(root,'worldbody')
    el(world,'light',pos=[-.5,-.4,3],dir=[.3,.2,-1],diffuse=[.6,.6,.6],castshadow='true')
    el(world,'light',pos=[1.5,1,2.2],dir=[-.5,-.4,-1],diffuse=[.5,.55,.65],castshadow='false')
    el(world,'geom',name='floor',type='plane',pos=[0,0,-.8],size=[3,3,.1],material='floor')
    el(world,'geom',name='existing_desk',type='box',pos=[width/2,depth/2,-thickness/2],size=[width/2,depth/2,thickness/2],rgba=[.39,.25,.16,1])
    for x in [.05,width-.05]:
        for y in [.05,depth-.05]:
            el(world,'geom',type='box',pos=[x,y,(-.8-thickness)/2],size=[.025,.025,(.8-thickness)/2],rgba=[.16,.19,.22,1])
    inventory, skipped=add_cad(el,world,asset,ASSETS,geometry_base,manifest)
    camera_entry=next(e for e in manifest['instances'] if e['part']=='camera_envelope_nominal')
    zed=el(world,'body',name='zed_optics_nominal',pos=np.asarray(camera_entry['translation_mm'])*.001,quat=quat(np.radians(camera_entry['rotation_deg_xyz'])))
    for name,x in [('zed_left',-.0315),('zed_right',.0315)]:
        el(zed,'geom',type='cylinder',pos=[x,-.017,.01325],euler=[90,0,0],size=[.009,.002],rgba=[.06,.32,.44,1],contype=0,conaffinity=0)
        el(zed,'camera',name=name,pos=[x,-.021,.01325],xyaxes=[-1,0,0,0,0,1],fovy=60)
    usb=next(e for e in manifest['instances'] if e['part']=='usb_plug_envelope')
    clip=next(e for e in manifest['instances'] if e['part']=='cable_clip')
    u=parts[usb['part']]
    cable_start=instance_point(usb,np.asarray(u['bbox_min'])+np.asarray(u['bbox_mm'])*[1,.5,.5])
    clip_height=parts[clip['part']]['bbox_min'][2]+parts[clip['part']]['bbox_mm'][2]-(detail['cable_clip']['cable_diameter']+2*detail['cable_clip']['wall'])/2
    clip_in=instance_point(clip,[-detail['cable_clip']['length_x']/2-8,0,clip_height])
    clip_out=instance_point(clip,[detail['cable_clip']['length_x']/2+8,0,clip_height])
    post=next(e for e in manifest['instances'] if e['instance']=='post_1')
    px,py=np.asarray(post['translation_mm'][:2])*.001
    route=[cable_start,cable_start+[.025,.035,.025],clip_out,clip_in,[px+.03,py+.03,clip_in[2]],[px+.03,py+.03,.04],[px+.03,depth+.035,.01]]
    for a,b in zip(route,route[1:]):
        el(world,'geom',type='capsule',fromto=[*a,*b],size=.0025,rgba=[.1,.11,.12,1],contype=0,conaffinity=0)
    # This unchanged official baseplate tessellation came from the prior frozen
    # CAD reference, not from the canceled printed robot-base design.
    plate=ASSETS/'cad_nexarm_baseplate_official.stl'
    plate_sha=hashlib.sha256(plate.read_bytes()).hexdigest()
    if plate_sha!='f13feb8e2eed30c4a056bd64284484bb03d5e95c8620203285b3c7d203427d64':
        raise ValueError('Official baseplate reference mesh changed')
    el(asset,'mesh',name='official_baseplate',file=plate.name,scale=[.001]*3)
    actuator=el(root,'actuator'); pose=[]; robots=[]; centers=[]
    for side in ['left','right']:
        joint1=options['initial_joint1_deg_provisional'][side]
        center=layout[side+'_base_center_from_front_left']; centers.append(center)
        x,y=np.asarray(center)*.001
        el(world,'geom',name='official_baseplate_'+side,type='mesh',mesh='official_baseplate',pos=[x,y,0],rgba=[.10,.12,.14,1],contype=0,conaffinity=0)
        for dx in [-.065,.065]:
            top,bottom=.017,-thickness-.022
            for pos,size in [([x+dx,-.009,(top+bottom)/2],[.008,.008,(top-bottom)/2]),([x+dx,.02,-thickness-.014],[.008,.03,.008]),([x+dx,.02,.011],[.008,.03,.006])]:
                el(world,'geom',type='box',pos=pos,size=size,rgba=[.12,.14,.17,1],contype=0,conaffinity=0)
            el(world,'geom',type='cylinder',pos=[x+dx,.036,-thickness-.007],size=[.004,.007],rgba=[.6,.65,.67,1],contype=0,conaffinity=0)
        robots.append(add_robot(el,world,asset,actuator,pose,ROOT,ASSETS,'follower_'+side,x,y,.005,90,False,initial_joint1_deg=joint1))
    # Keep group 1 exclusive to the stand so visibility counterfactuals do not
    # accidentally remove robot meshes imported with the same default group.
    for geom in world.iter('geom'):
        if geom.get('name','').startswith('follower_'):
            geom.set('group','2')
    for i,(x,y,c) in enumerate([(.39,.30,[.94,.31,.23,1]),(.48,.27,[.96,.71,.22,1]),(.56,.33,[.24,.68,.48,1])]):
        b=el(world,'body',name=f'block_{i}',pos=[x,y,.024]); el(b,'freejoint'); pose.extend([x,y,.024,1,0,0,0])
        el(b,'geom',type='box',size=[.021]*3,rgba=c,mass=.04)
    for x in [.29,.62]:
        el(world,'geom',type='box',pos=[x,.40,.002],size=[.07,.065,.002],rgba=[.18,.26,.32,1],contype=0,conaffinity=0)
    optical_center=instance_point(camera_entry,[0,-21,13.25])
    support_mid=[px,py-.04,optical_center[2]/2+.035]
    camera(world,'overview',[1.36,-1.15,1.20],[width/2,depth/2,.25],43)
    camera(world,'front',[width/2,-1.40,.92],[width/2,depth/2,.27],40)
    camera(world,'top',[width/2,depth/2,1.4],[width/2,depth/2,0],46)
    camera(world,'mount_close',optical_center+[.26,-.29,.24],optical_center,37)
    camera(world,'support_close',[px-.52,py-.55,.48],support_mid,48)
    camera(world,'support_front',[px,py-1.20,support_mid[2]],support_mid,45)
    camera(world,'support_side',[px+1.05,py-.04,support_mid[2]],support_mid,46)
    camera(world,'clamp_close',[px-.23,depth+.28,.17],[px,depth-.05,-.005],35)
    key=el(root,'keyframe'); el(key,'key',name='layout',qpos=pose)
    ET.indent(root,space='  ')
    ET.ElementTree(root).write(OUT/'scene.xml',encoding='utf-8',xml_declaration=True)
    round_number=snapshot.get('source_round')
    superseded=round_number == 7
    report={
      'status':'camera-only candidate layout, not a calibrated digital twin',
      'units':'CAD mm scaled by .001; runtime m/rad',
      'candidate_status':f'Round {round_number} frozen compact stand; consult matching independent reviews; fit/load/vibration unverified',
      'superseded_by_symmetry_request':superseded,
      'symmetry_requirement':'Left-right symmetric main structure, centered camera, post and clamp; one-sided USB permitted',
      'symmetry_design_metadata':cfg.get('symmetry',{}),
      'source_layout':snapshot['path']+'/'+directory+'/assembly_manifest.json',
      'angle_derivation':angle_derivation,
      'scene_layout_adjustment':{'source_desk_width_depth_thickness_mm':source_desk_mm,
          'user_measurement':measurement_path.relative_to(ROOT).as_posix(),
          'user_measurement_sha256':hashlib.sha256(measurement_path.read_bytes()).hexdigest(),
          'stand_rigid_translation_mm':delta_mm.tolist(),
          'frozen_instance_source_translations_mm':source_transforms,
          'rule':'Every imported stand/camera/cable-clip instance translated rigidly to the measured rear edge; meshes, rotations and stand-relative geometry unchanged. Desk reference replaced analytically; follower and task positions remain front-referenced.',
          'review_boundary':'Frozen reviews concern source CAD; current view coverage is separately checked after this layout adjustment. No dynamic/physical validation.'},
      'cad_snapshot':snapshot,'cad_imports':inventory,'skipped_cad_instances':skipped,
      'robot_geometry':robots,'robot_instances':['follower_left','follower_right'],
      'user_layout_update':{'leaders_in_simulation':False,'base_centers_mm':centers,'spacing_mm':float(np.linalg.norm(np.subtract(*centers))),'spacing_source':options['follower_base_center_spacing_source'],'measured_spacing_mm':options['follower_base_center_spacing_measured_mm'],'fixed_base_yaw_deg':90,'initial_joint1_deg':options['initial_joint1_deg_provisional'],'pose_note':options['pose_note'],'measurement_source':'references/user_measurements/measurements.json','dimensions':f'User-reported spacing {spacing_mm} mm. Front offset 75 mm and desk X width 900 mm remain provisional. Base footprint approximately 170-180 x 120 mm','reference_baseplate':'official 168 x 120 x 5 mm mesh retained unscaled; physical variant unconfirmed','baseplate_mesh_sha256':plate_sha},
      'mechanical_scope':'Only compact ZED stand is new printed hardware; desk and OEM follower baseplates/clamps retained; no printed platform or robot base modules',
      'manufacturing':{'bom':snapshot['path']+'/'+directory+'/bom.json','printed_instances':bom['printed_instances'],'distinct_printed_parts':bom['distinct_printed_parts'],'longest_piece_mm':max(p['max_edge_mm'] for p in bom['parts']),'source_bom_solid_volume_mass_estimate_g':bom['total_mass_g_solid_estimate'],'mass_limit':'Source 75-degree BOM estimate only; selected-angle manufacturing BOM pending. Not slicer weight or print-time estimate.','selected_angle_bom_matches_source':angle_derivation is None},
      'analytic_support':{'nominal_desk_width_depth_thickness_mm':list(np.array([width,depth,thickness])*1000),'measured_axes':['depth_y','thickness'],'provisional_axes':['width_x'],'scope':'desk and free task blocks contact only; no printed tabletop'},
      'cameras':['zed_left','zed_right','follower_left_wrist','follower_right_wrist'],
      'optics':{'zed_optical_center_m':optical_center.tolist(),'zed_pitch_down_deg':camera_entry['rotation_deg_xyz'][0],'fov':'nominal 60 deg vertical; uncalibrated; no stereo depth simulation','wrist_reference':'references/robot_model_research/wrist_camera_research/source_manifest.json','wrist_geometry':'source URDF mesh retained and colored black; exact photographed bracket/lens shape and optical extrinsics unconfirmed','wrist_user_reported_megapixels':0.5},
      'cable_route':{'points_m':[list(p) for p in route],'scope':'illustrative only; bend radius, clearance and flexible dynamics not validated'},
      'collision_scope':'analytic desk and blocks only; imported robot and CAD meshes visual only',
      'hardware_access':False,'policy_connected':False,'training_environment_validated':False,
      'unresolved_cad_interfaces':manifest.get('unresolved_interfaces',[]),
      'matching_cad_reviews':[]
    }
    assembly_hash=snapshot['files_sha256'][directory+'/assembly_manifest.json']
    for path in sorted((ROOT/'review').glob('supervisor_formal_round_*.json')):
        review=json.loads(path.read_text(encoding='utf-8'))
        baseline=review.get('baseline',{})
        key_hashes=review.get('reviewed_baseline',{}).get('key_sha256',{})
        if baseline.get('manifest_sha256') == assembly_hash or baseline.get('assembly_manifest_sha256') == assembly_hash or key_hashes.get(directory+'/assembly_manifest.json') == assembly_hash:
            report['matching_cad_reviews'].append({'path':path.relative_to(ROOT).as_posix(),
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'verdict':review.get('verdict'),
                'finding_ids':[f['id'] for f in review.get('findings',[])]})
    (OUT/'scene_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'scene':str(OUT/'scene.xml'),'cad_instances':len(inventory),'optical_center_m':optical_center.tolist(),'printing':report['manufacturing']},indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--pitch',type=int)
    build(parser.parse_args().pitch)
