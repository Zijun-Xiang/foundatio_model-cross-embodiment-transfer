"""Independent published-solid checks and escape paths; no author pair exclusions."""
import datetime,importlib.util,json,math,pathlib,time
import cadquery as cq
import numpy as np
import trimesh
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round007_snapshot';O=S/'cad/camera_stand/out';DEST=W/'cad_round007_geometry_results.json'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'errors_fail':True};t0=time.perf_counter()
pm=read(O/'parts_manifest.json');man=read(O/'assembly_manifest.json');bom=read(O/'bom.json');params=read(S/'cad/camera_stand/stand_parameters.json')
parts={};checks={};meshes={}
for n,r in pm.items():
    s=cq.importers.importStep(str(S/r['step'])).val();m=trimesh.load(S/r['stl'],force='mesh');parts[n]=s;meshes[n]=m;v=s.Volume();delta=abs(m.volume-v)/max(v,1)
    c={'valid_STEP':s.isValid(),'solids':len(s.Solids()),'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'bodies':len(m.split(only_watertight=False)),'extents':m.extents.tolist(),'STEP_volume_mm3':v,'STL_volume_mm3':float(m.volume),'relative_volume_error':delta,'printed':r.get('printed',True)}
    c['pass']=bool(c['valid_STEP'] and c['solids']==1 and c['watertight'] and c['winding_consistent'] and c['bodies']==1 and math.isfinite(m.volume) and m.volume>0 and delta<=.01 and (not c['printed'] or max(m.extents)<=200.0001));checks[n]=c
rep['parts']=checks;inst={i['instance']:i for i in man['instances']};solids={n:q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm'])[0] for n,i in inst.items()}
rep['manifest_pairwise']=q.pairwise(solids)
whole=cq.importers.importStep(str(O/'step/assembly_camera_stand.step')).val().Solids();unmatched=set(range(len(whole)));mapping={};full={}
for n,s in solids.items():
    dist,j=min((float((s.Center()-whole[j].Center()).Length),j) for j in unmatched);unmatched.remove(j);full[n]=whole[j];mapping[n]={'centre_delta_mm':dist,'bbox_max_delta_mm':max(abs(a-b) for a,b in zip(q.bbox(s),q.bbox(whole[j])))}
rep['step_pairwise']=q.pairwise(full);rep['STEP_correspondence']=mapping
rep['pad_manufacturing']={}
for r in bom['parts']:
    if not r.get('pad_mapping'):continue
    p=r['pad_mapping'];axis={'x':0,'y':1,'z':2}[p['thickness_axis']];installed=next(k for k,v in bom['pad_free_vs_installed'].items() if v['manufactured_as']==r['part'])
    rep['pad_manufacturing'][r['part']]={'BOM_STL':r['stl'],'free_mm':float(meshes[r['part']].extents[axis]),'installed_reference_mm':float(meshes[installed].extents[axis]),'manufactured_part_printed':pm[r['part']]['printed'],'installed_reference_printed':pm[installed]['printed'],'delta_mm':float(meshes[r['part']].extents[axis]-meshes[installed].extents[axis])}
contact_pairs=[('cam_retention_bar','cam_soft_pad_top'),('cam_soft_pad_top','cam_camera_envelope_nominal'),('cam_camera_envelope_nominal','cam_soft_pad_floor'),('cam_soft_pad_floor','cam_cradle'),('cam_camera_envelope_nominal','cam_soft_pad_rear'),('cam_soft_pad_rear','cam_cradle')]
rep['contact_chain']={a+'|'+b:{'distance_mm':solids[a].distance(solids[b]),'overlap_mm3':q.overlap(solids[a],solids[b])} for a,b in contact_pairs}
def collision_report(shape,exclude):
    vals={n:q.overlap(shape,s) for n,s in solids.items() if n not in exclude};return {'checked':len(vals),'positive_intersections_mm3':{n:v for n,v in vals.items() if v>1e-5},'max_volume_mm3':max(vals.values())}
# Exact union of all translated wedges for global X in [0,80]. New wedge is
# an extrusion in X; extending extrusion by 80 is its exact continuous sweep.
wi=inst['clamp_wedge'];wx,wy,wz=wi['translation_mm'];width=params['clamp']['width_x']-2*params['clamp']['wedge_width_margin'];ln=params['clamp']['wedge_length'];thin=params['clamp']['wedge_min_thickness'];thick=thin+params['clamp']['wedge_slope']*ln
sweep=cq.Workplane('YZ').polyline([(0,0),(-ln,0),(-ln,-thick),(0,-thin)]).close().extrude(width+80).val().translate((wx-width/2,wy,wz))
rep['wedge_positive_X_exit']={'continuous_sweep_mm':80,'collisions':collision_report(sweep,{'clamp_wedge'}),'start_bbox':q.bbox(solids['clamp_wedge']),'end_bbox':q.bbox(solids['clamp_wedge'].translate((80,0,0))),'clamp_bbox':q.bbox(solids['clamp_base'])}
# Conservative continuous swept envelopes for shaft/head/barbs. These contain
# the actual slotted snap pin, so zero collisions also prove the actual path clear.
pi=inst['pin_clamp_wedge'];px,py,pz=pi['translation_mm'];shaft=pm[pi['part']]['shaft']
def cylx(r,l,x,y,z):return cq.Solid.makeCylinder(r,l,cq.Vector(x,y,z),cq.Vector(1,0,0))
def lift_capsule(r,l,x,y,z,lift):
    a=cylx(r,l,x,y,z);b=a.translate((0,0,lift));rect=cq.Solid.makeBox(l,2*r,lift,cq.Vector(x,y-r,z));return a.fuse(b,rect)
caps=[(2.5,shaft,px-shaft),(4.,2.,px-shaft-2),(3.1,4.,px-4.)]
lift=5.
up=cq.Compound.makeCompound([lift_capsule(r,l,x,py,pz,lift) for r,l,x in caps]);out=cq.Compound.makeCompound([cylx(r,l+80,x,py,pz+lift) for r,l,x in caps])
envelope_start=cq.Compound.makeCompound([cylx(r,l,x,py,pz) for r,l,x in caps])
pin_actual=solids['pin_clamp_wedge']
rep['pin_escape']={'start_envelope_covers_pin_volume_mm3':q.overlap(envelope_start,pin_actual),'actual_volume_mm3':pin_actual.Volume(),'upward_path_mm':lift,'upward_continuous_envelope':collision_report(up,{'pin_clamp_wedge'}),'then_positive_X_path_mm':80,'axial_continuous_envelope':collision_report(out,{'pin_clamp_wedge'}),'pin_end_bbox':q.bbox(pin_actual.translate((80,0,lift))),'squeeze_or_tine_deformation':False}
axis_height=1.;slope=params['clamp']['wedge_slope'];hole_r=2.8;dist=axis_height/math.sqrt(1+slope*slope)
rep['pin_hole_opening']={'declared_face_opening_mm':pm['clamp_base']['face_opening_mm'],'actual_hole_diameter_mm':2*hole_r,'shaft_diameter_mm':5,'axis_vertical_above_face_mm':axis_height,'normal_distance_mm':dist,'actual_face_chord_mm':2*math.sqrt(hole_r*hole_r-dist*dist),'note':'Hole is open upward and axis is above the face. Chord size alone cannot establish capture; the escape proof uses actual solids.'}
# Read the frozen selector directly to test desk thicknesses between the four
# author samples; this mutates only in-memory CAD dictionaries, not any source.
spec=importlib.util.spec_from_file_location('cad7_review_inmemory',S/'cad/camera_stand/build_camera_stand.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);cl=m.build_clamp_base()
rows=[]
for k in range(801):
    td=19+k*.01;sel=m.pin_for_thickness(cl,td)
    if not sel['found'] or sel['stop_height_mm']<params['clamp']['min_stop_height_mm']:rows.append({'thickness_mm':round(td,2),**sel})
rep['thickness_range']={'samples':801,'failed_stop_height_samples':len(rows),'first_failures':rows[:6],'representative_19_5':m.pin_for_thickness(cl,19.5),'representative_20':m.pin_for_thickness(cl,20),'author_sample_thicknesses':[19,23,25,27]}
rep['horizontal_pin_bed_clearance']={'head_radius_mm':4,'shaft_radius_mm':2.5,'shaft_to_bed_gap_when_head_tangent_mm':1.5,'BOM_supports':{r['part']:r['supports'] for r in bom['parts'] if r['part'].startswith('pin_')},'scope':'Geometric gap for a horizontal circular-headed pin; no slicer or physical-print outcome inferred.'}
rep['seconds']=time.perf_counter()-t0;DEST.write_text(json.dumps(rep,indent=2),encoding='utf-8')
print(json.dumps({'parts_pass':sum(v['pass'] for v in checks.values()),'parts':len(checks),'pairs':rep['manifest_pairwise']['pairs'],'manifest_pass':rep['manifest_pairwise']['pass'],'STEP_pass':rep['step_pairwise']['pass'],'wedge_exit':rep['wedge_positive_X_exit'],'pin_escape':rep['pin_escape'],'thickness':rep['thickness_range']},indent=2),flush=True)
