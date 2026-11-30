"""Only changed cradle + bar/pad path, real old-part negative control, retention/contact regression."""
import datetime,hashlib,json,pathlib,time
import cadquery as cq
import numpy as np
import trimesh
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round017_snapshot';P=W/'cad_round014_snapshot';O=S/'cad/camera_stand/out'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
t0=time.perf_counter();ii={i['instance']:i for i in read(O/'assembly_manifest.json')['instances']};oi={i['instance']:i for i in read(P/'cad/camera_stand/out/assembly_manifest.json')['instances']};parts={};solids={}
for n,i in ii.items():
    if i['part'] not in parts:parts[i['part']]=cq.importers.importStep(str(S/i['step'])).val()
    solids[n]=q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm'])[0]
r={'scope':__doc__,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'all_27_instance_transforms_unchanged':all(n in oi and all(i[k]==oi[n][k] for k in ['part','translation_mm','rotation_deg_xyz']) for n,i in ii.items())}
newfiles={p.name:p for p in (O/'stl').glob('*.stl')};oldfiles={p.name:p for p in (P/'cad/camera_stand/out/stl').glob('*.stl')}
r['STL_same']=[n for n in sorted(newfiles.keys()&oldfiles.keys()) if sha(newfiles[n])==sha(oldfiles[n])];r['STL_changed']=[n for n in sorted(newfiles.keys()&oldfiles.keys()) if sha(newfiles[n])!=sha(oldfiles[n])];r['STL_added']=sorted(newfiles.keys()-oldfiles.keys())
r['new_meshes']={}
for n in ['zed_cradle','zed_cradle_NO_PAD_CHANNEL_negative_control']:
    m=trimesh.load(O/'stl'/f'{n}.stl',force='mesh');s=parts.get(n)
    if s is None:s=cq.importers.importStep(str(O/'step'/f'{n}.step')).val()
    r['new_meshes'][n]={'STEP_valid':s.isValid(),'STEP_solids':len(s.Solids()),'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'mesh_bodies':len(m.split(only_watertight=False)),'extents_mm':m.extents.tolist(),'relative_volume_error':abs(m.volume-s.Volume())/s.Volume()}
old_cr=cq.importers.importStep(str(P/oi['cam_cradle']['step'])).val();new_cr=parts['zed_cradle'];iv=q.overlap(new_cr,old_cr)
r['cradle_difference']={'old_mm3':old_cr.Volume(),'new_mm3':new_cr.Volume(),'removed_mm3':old_cr.Volume()-iv,'added_mm3':max(0.,new_cr.Volume()-iv)}
old_world=q.rigid(old_cr,ii['cam_cradle']['rotation_deg_xyz'],ii['cam_cradle']['translation_mm'])[0]
r['changed_cradle_static_pairs']={n:q.overlap(solids['cam_cradle'],s) for n,s in solids.items() if n!='cam_cradle'}
moving=['cam_retention_bar','cam_soft_pad_top'];skip=set(moving+['cam_pin_ear_left','cam_pin_ear_right','cam_usb_plug_envelope']);blockers={n:s for n,s in solids.items() if n not in skip}
r['co_motion_samples']={'step_mm':.5,'range_mm':[0,160],'positive':[]}
for j in range(321):
    dx=j*.5
    for n in moving:
        moved=solids[n].translate((dx,0,0))
        for b,s in blockers.items():
            v=q.overlap(moved,s)
            if v>.01:r['co_motion_samples']['positive'].append({'moving':n,'travel_mm':dx,'blocker':b,'volume_mm3':v})
i=ii['cam_soft_pad_top'];b=parts[i['part']].BoundingBox()
def sweep(extra=0):
    # top remains registered: free-state pad extends 0.5mm farther DOWN.
    box=cq.Solid.makeBox(b.xlen+160,b.ylen,b.zlen+extra,cq.Vector(b.xmin,b.ymin,b.zmin-extra))
    return q.rigid(box,i['rotation_deg_xyz'],i['translation_mm'])[0]
sw=sweep();r['installed_pad_continuous_sweep']={k:v for k,s in blockers.items() if (v:=q.overlap(sw,s))>.01}
r['actual_Round14_negative_control_mm3']=q.overlap(sw,old_world)
r['free_pad_clearance']={'free_pad_mm':2.5,'installed_pad_mm':2.,'declared_precompression_mm':.5,'free_sweep_overlap':{k:v for k,s in blockers.items() if (v:=q.overlap(sweep(.5),s))>.01},'note':'Free material compresses during entry; this is a geometric envelope, not a TPU force model.'}
# Find the maximum extra lower protrusion that still clears the rigid cradle.
lo,hi=0.,.5
for _ in range(32):
    mid=(lo+hi)/2
    if q.overlap(sweep(mid),solids['cam_cradle'])>1e-6:hi=mid
    else:lo=mid
r['free_pad_clearance']['extra_allowed_before_cradle_hit_mm']=lo
r['free_pad_clearance']['minimum_free_pad_entry_compression_estimate_mm']=.5-lo
# Actual contact faces for the support ledges in the common cradle frame.
_,cr_rot=q.rigid(new_cr,ii['cam_cradle']['rotation_deg_xyz'],ii['cam_cradle']['translation_mm'])
bar_rel=cr_rot.T@(np.asarray(ii['cam_retention_bar']['translation_mm'])-np.asarray(ii['cam_cradle']['translation_mm']))
assert ii['cam_retention_bar']['rotation_deg_xyz']==ii['cam_cradle']['rotation_deg_xyz']
bar=parts['zed_retention_bar'].translate(tuple(float(x) for x in bar_rel))
contact=[]
for face in new_cr.Faces():
    bb=face.BoundingBox()
    if bb.zlen<1e-6 and abs(bb.zmin-bar_rel[2])<1e-6:
        common=face.intersect(bar)
        if common.Area()>1e-8:contact.append({'area_mm2':common.Area(),'bounds':q.bbox(common)})
r['bar_cradle_ledge_contact']={'faces':contact,'area_mm2_total':sum(v['area_mm2'] for v in contact),'note':'Geometric contact area only. Narrow ledges require material/load validation; no strength calculation.'}
ret={x['instance']:x for x in read(O/'interference_report.json')['stand']['retention']};r['pin_capture']={}
for n in ['cam_pin_dovetail_lock','cam_pin_ear_left','cam_pin_ear_right']:
    i=ii[n];travel=ret[n]['engagement_beyond_exit_face']+3.5 if ret[n]['snap'] else 6.
    shifted=q.rigid(parts[i['part']].translate((0,0,travel)),i['rotation_deg_xyz'],i['translation_mm'])[0]
    r['pin_capture'][n]={'snap':ret[n]['snap'],'travel_local_Z_mm':travel,'positive':{k:v for k,s in solids.items() if k!=n and (v:=q.overlap(shifted,s))>.01}}
contacts=[('cam_retention_bar','cam_soft_pad_top'),('cam_soft_pad_top','cam_camera_envelope_nominal'),('cam_camera_envelope_nominal','cam_soft_pad_floor'),('cam_soft_pad_floor','cam_cradle'),('cam_camera_envelope_nominal','cam_soft_pad_rear'),('cam_soft_pad_rear','cam_cradle')]
r['pad_contacts']={a+'|'+b:{'distance_mm':solids[a].distance(solids[b]),'volume_mm3':q.overlap(solids[a],solids[b])} for a,b in contacts}
whole=cq.importers.importStep(str(O/'step/assembly_camera_stand.step')).val().Solids()
dist,j=min((float((solids['cam_cradle'].Center()-s.Center()).Length),j) for j,s in enumerate(whole))
r['full_STEP_changed_cradle']={'solids':len(whole),'centre_delta_mm':dist,'bbox_delta_mm':max(abs(x-y) for x,y in zip(q.bbox(solids['cam_cradle']),q.bbox(whole[j])))}
r['seconds']=time.perf_counter()-t0;(W/'cad_round017_targeted_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'transforms_same':r['all_27_instance_transforms_unchanged'],'STL_same_count':len(r['STL_same']),'STL_changed':r['STL_changed'],'STL_added':r['STL_added'],'cradle_difference':r['cradle_difference'],'static_hits':{n:v for n,v in r['changed_cradle_static_pairs'].items() if v>.01},'group_hits':len(r['co_motion_samples']['positive']),'continuous_pad_sweep':r['installed_pad_continuous_sweep'],'old_negative_mm3':r['actual_Round14_negative_control_mm3'],'free_pad':r['free_pad_clearance'],'ledge_contact':r['bar_cradle_ledge_contact'],'pin_capture':r['pin_capture'],'seconds':r['seconds']},indent=2))
