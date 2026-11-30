"""Round14: exported 45-degree solids, actual transforms, installation and camera paths. Offline only."""
import datetime, json, math, pathlib, time
import cadquery as cq
import numpy as np
import trimesh
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round014_snapshot';P=W/'cad_round011_snapshot';O=S/'cad/camera_stand/out'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save():
    r['seconds']=time.perf_counter()-t0
    (W/'cad_round014_targeted_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
t0=time.perf_counter();r={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':__doc__,'exceptions_are_failures':True}
pm=read(O/'parts_manifest.json');oldpm=read(P/'cad/camera_stand/out/parts_manifest.json');man=read(O/'assembly_manifest.json');params=read(S/'cad/camera_stand/stand_parameters.json')
ii={i['instance']:i for i in man['instances']};parts={};solids={}
for n,i in ii.items():
    if i['part'] not in parts:parts[i['part']]=cq.importers.importStep(str(S/i['step'])).val()
    solids[n]=q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm'])[0]
r['new_mesh_checks']={}
for n in ['angle_block_45deg','angle_block_60deg','desk_nominal_reference']:
    m=trimesh.load(S/pm[n]['stl'],force='mesh');s=parts.get(n)
    if s is None:s=cq.importers.importStep(str(S/pm[n]['step'])).val()
    row={'STEP_valid':s.isValid(),'STEP_solids':len(s.Solids()),'mesh_watertight':bool(m.is_watertight),'mesh_consistent':bool(m.is_winding_consistent),'mesh_bodies':len(m.split(only_watertight=False)),'extents_mm':m.extents.tolist(),'STEP_volume_mm3':float(s.Volume()),'mesh_volume_mm3':float(m.volume),'relative_volume_error':abs(float(m.volume)-s.Volume())/s.Volume()}
    row['pass']=row['STEP_valid'] and row['STEP_solids']==1 and row['mesh_watertight'] and row['mesh_consistent'] and row['mesh_bodies']==1 and row['relative_volume_error']<.01
    r['new_mesh_checks'][n]=row
r['old_STEP_shape_comparison']={}
for n,s in parts.items():
    if n not in oldpm or n=='desk_nominal_reference':continue
    old=cq.importers.importStep(str(P/oldpm[n]['step'])).val();iv=q.overlap(s,old)
    r['old_STEP_shape_comparison'][n]={'bbox_max_delta_mm':max(abs(a-b) for a,b in zip(q.bbox(s),q.bbox(old))),'symmetric_difference_volume_mm3':max(0.,s.Volume()+old.Volume()-2*iv)}
r['current45_pairwise']=q.pairwise(solids)
whole=cq.importers.importStep(str(O/'step/assembly_camera_stand.step')).val().Solids();unmatched=set(range(len(whole)));mapping={}
for n,s in solids.items():
    d,j=min((float((s.Center()-whole[j].Center()).Length),j) for j in unmatched);unmatched.remove(j)
    mapping[n]={'centre_delta_mm':d,'bbox_delta_mm':max(abs(a-b) for a,b in zip(q.bbox(s),q.bbox(whole[j])))}
r['full_STEP_instance_correspondence']={'solids':len(whole),'unmatched':sorted(unmatched),'mapping':mapping}
contact_pairs=[('cam_retention_bar','cam_soft_pad_top'),('cam_soft_pad_top','cam_camera_envelope_nominal'),('cam_camera_envelope_nominal','cam_soft_pad_floor'),('cam_soft_pad_floor','cam_cradle'),('cam_camera_envelope_nominal','cam_soft_pad_rear'),('cam_soft_pad_rear','cam_cradle')]
r['contact_chain']={a+'|'+b:{'distance_mm':solids[a].distance(solids[b]),'overlap_mm3':q.overlap(solids[a],solids[b])} for a,b in contact_pairs}
r['angle45_mirror_fraction']=q.overlap(solids['cam_angle_block_45deg'],solids['cam_angle_block_45deg'].mirror('YZ',(params['camera']['x'],0,0)))/solids['cam_angle_block_45deg'].Volume()

# Compare distinct coordinate definitions, not just the word "centre".
i=ii['cam_camera_envelope_nominal'];_,rot=q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm']);t=np.array(i['translation_mm'])
centre=rot@np.array([0,0,13.25])+t;optical=rot@np.array([0,-21,13.25])+t
r['camera_reference_points']={'geometry_centre_mm':centre.tolist(),'root_nominal_optical_point_mm':optical.tolist(),'local_optical_point_mm':[0,-21,13.25],'delta_is_reference_definition_not_body_transform':True,'note':'Root supplied local optical point; its real calibration is unverified. Identical body poses are separately established by identity_probe.'}

# Actual clamp solid and a complete straight swept desk slab. Wedge and stop
# pins are absent during installation. A +local Y slab translation is the
# reverse of bringing the rear-edge clamp toward the desk.
clamp=parts['clamp_base'];dk=params['desk'];c=params['clamp'];depth=c['bottom_arm_depth'];width=dk['width_x'];hneed=dk['thickness_nominal']+c['install_clearance_total_mm']
r['installation_channel']={'required_mm':hneed,'nominal_board_mm':dk['thickness_nominal'],'total_allowance_mm':hneed-dk['thickness_nominal'],'wedge_and_stop_pins_absent':True,'swept_local_Y_mm':[0,depth+300],'slab_tests':{}}
for height in [25.,27.,27.5]:
    slab=cq.Solid.makeBox(width,depth+300,height,cq.Vector(-width/2,0,-height))
    r['installation_channel']['slab_tests'][str(height)]={'overlap_mm3':q.overlap(slab,clamp)}
r['nominal_wedge_contacts']={n:{'distance_mm':solids['clamp_wedge'].distance(solids[n]),'overlap_mm3':q.overlap(solids['clamp_wedge'],solids[n])} for n in ['clamp_base','desk_nominal_reference']}
save();print('mesh, correspondence, 351 pairs, pads, installation checked',flush=True)

steps=read(O/'assembly_sequence.json')['steps'];stage={n:x['step'] for x in steps for n in x['instances']}
ret={x['instance']:x for x in read(O/'interference_report.json')['stand']['retention']}
r['camera_pin_approaches']={};r['camera_pin_capture']={}
for n in ['cam_pin_block_crossbar','cam_pin_dovetail_lock','cam_pin_ear_left','cam_pin_ear_right']:
    i=ii[n];length=pm[i['part']]['shaft'];rot=i['rotation_deg_xyz'];t=i['translation_mm']
    corridor=cq.Solid.makeCylinder(4,length,cq.Vector(0,0,length+2),cq.Vector(0,0,1));corridor=q.rigid(corridor,rot,t)[0]
    hits={k:q.overlap(corridor,s) for k,s in solids.items() if k!=n and stage.get(k,99)<=stage[n]}
    r['camera_pin_approaches'][n]={'stage':stage[n],'positive':{k:v for k,v in hits.items() if v>.01},'checked':len(hits)}
    travel=ret[n]['engagement_beyond_exit_face']+3.5 if ret[n]['snap'] else 6.
    shifted=q.rigid(parts[i['part']].translate((0,0,travel)),rot,t)[0]
    hits={k:q.overlap(shifted,s) for k,s in solids.items() if k!=n}
    r['camera_pin_capture'][n]={'snap':ret[n]['snap'],'withdrawal_translation_local_Z_mm':travel,'positive':{k:v for k,v in hits.items() if v>.01},'note':'Rigid catch only; snap elasticity/release force not simulated. Plain lock pin must be captured by installed pad/camera.'}

# Continuous conservative plug path; unlike the author mount-only check this
# includes the stand, cable clip and all other actual exported solids.
n='cam_usb_plug_envelope';i=ii[n];b=parts[i['part']].BoundingBox();travel=100.
usb=cq.Solid.makeBox(b.xlen+travel,b.ylen,b.zlen,cq.Vector(b.xmin,b.ymin,b.zmin));usb=q.rigid(usb,i['rotation_deg_xyz'],i['translation_mm'])[0]
hits={k:q.overlap(usb,s) for k,s in solids.items() if k not in [n,'cam_camera_envelope_nominal']}
r['USB_continuous_withdrawal']={'local_axis':'+X','global_axis':'+X','travel_mm':travel,'positive':{k:v for k,v in hits.items() if v>.01},'checked':len(hits),'note':'Nominal straight rigid plug envelope only; cable bend radius and real connector dimensions unmeasured.'}

# Actual-part staged translations (finite samples). They complement the
# previous rigid-mount interface evidence; do not claim a full hand/tool sweep.
r['sampled_assembly_paths']={}
for n,axis,travel,step,exclude in [
    ('cam_angle_block_45deg',(0,0,1),50.,.5,{'cam_pin_block_crossbar'}),
    ('cam_cradle',(1,0,0),160.,1.,{'cam_pin_dovetail_lock'}),
    ('cam_retention_bar',(1,0,0),160.,1.,{'cam_pin_ear_left','cam_pin_ear_right','cam_usb_plug_envelope'})]:
    blockers={k:v for k,v in solids.items() if k!=n and k not in exclude and stage.get(k,99)<=stage[n]}
    hits=[]
    for value in np.arange(0,travel+step/2,step):
        moved=solids[n].translate(tuple(float(value*x) for x in axis))
        for k,v in blockers.items():
            ov=q.overlap(moved,v)
            if ov>.01:hits.append({'travel_mm':float(value),'blocker':k,'overlap_mm3':ov})
    r['sampled_assembly_paths'][n]={'direction_from_installed':list(axis),'travel_mm':travel,'sample_step_mm':step,'checked_per_sample':len(blockers),'positive':hits}
save()
print(json.dumps({'new_meshes_pass':all(v['pass'] for v in r['new_mesh_checks'].values()),'common_STEP_max_difference_mm3':max(x['symmetric_difference_volume_mm3'] for x in r['old_STEP_shape_comparison'].values()),'pairwise':r['current45_pairwise'],'angle45_mirror_fraction':r['angle45_mirror_fraction'],'installation_channel':r['installation_channel'],'pin_approach_hits':{k:v for k,v in r['camera_pin_approaches'].items() if v['positive']},'pin_capture':r['camera_pin_capture'],'USB':r['USB_continuous_withdrawal'],'path_hits':{k:v for k,v in r['sampled_assembly_paths'].items() if v['positive']},'camera_reference_points':r['camera_reference_points'],'seconds':r['seconds']},indent=2),flush=True)
