"""Bounded reviewer diagnostics: actual insertion strokes and negative controls."""
import hashlib, importlib.util, json, pathlib
from unittest.mock import patch
import cadquery as cq
import numpy as np
import trimesh
import cad_round003_independent_probe as q

WORK=pathlib.Path(__file__).resolve().parent
SNAP=WORK/'cad_round003_snapshot'
spec=importlib.util.spec_from_file_location('cad_under_review',SNAP/'cad/build_cad.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
manifest=json.loads((SNAP/'cad/out/assembly_manifest.json').read_text(encoding='utf-8'))
pm=json.loads((SNAP/'cad/out/parts_manifest.json').read_text(encoding='utf-8'))
prior=json.loads((WORK/'cad_round003_independent_results.json').read_text(encoding='utf-8'))
parts={name:cq.importers.importStep(str(SNAP/row['step'])).val() for name,row in pm.items()}
q.parts=parts
all_step=cq.importers.importStep(str(SNAP/'cad/out/step/assembly_bench_full.step')).val().Solids()
solids={name:all_step[row['step_solid_index']] for name,row in prior['bench_step_correspondence']['instances'].items()}
report={}
report['source_rebuild']={'stl_sha256_equal':{},'assembly_manifest_equal_except_timestamp':False}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,row in pm.items():
    report['source_rebuild']['stl_sha256_equal'][name]=sha(SNAP/row['stl'])==sha(WORK/'cad_round003_rebuilt'/row['stl'])
rebuilt=json.loads((WORK/'cad_round003_rebuilt/cad/out/assembly_manifest.json').read_text(encoding='utf-8'))
report['source_rebuild']['assembly_manifest_equal_except_timestamp']={k:v for k,v in manifest.items() if k!='generated_at'}=={k:v for k,v in rebuilt.items() if k!='generated_at'}
targets={'cam_soft_pad_floor':['cam_camera_envelope_nominal','cam_cradle','cam_pin_dovetail_lock'], 'cam_soft_pad_rear':['cam_camera_envelope_nominal','cam_cradle'], 'cam_soft_pad_top':['cam_camera_envelope_nominal','cam_retention_bar']}
report['full_precision_pad_distances']={a:{b:float(solids[a].distance(solids[b])) for b in bs} for a,bs in targets.items()}

# Synthetic, labelled negative controls; original implementation/files are unchanged.
class BooleanFailure:
    def val(self):return cq.Workplane('XY').box(10,10,10).val()
    def intersect(self,other):raise RuntimeError('reviewer injected boolean failure')
bad_scene=m.Scene('reviewer_negative_control')
bad_scene.solids={'a':BooleanFailure(),'b':BooleanFailure()}
report['injected_boolean_exception']=bad_scene.pairwise_interference()
fake_mesh=trimesh.creation.box(extents=[10,10,10])
with patch.object(trimesh,'load',return_value=fake_mesh):
    report['injected_mesh_volume_mismatch']=m.mesh_checks({'synthetic_test_only':{'exported':True,'stl':'synthetic_test_only.stl','cad_volume_mm3':100,'printed':True}})

# A stroke clearing the receiving hole, rather than an arbitrary hand envelope.
# Pins need length+2 mm from final seating. Peg shaft 12 mm clears the 5 mm pin.
paths={}
for inst in manifest['instances']:
    name=inst['instance']
    if not (inst['part'].startswith('pin_') or inst['part']=='retaining_peg'):continue
    peg=inst['part']=='retaining_peg'
    travel=12 if peg else float(inst['part'].rsplit('_',1)[-1])+2
    exclude={name}
    if not peg:exclude.add(name.replace('pin_','peg_',1))
    if name=='cam_pin_dovetail_lock':exclude.update({'cam_camera_envelope_nominal','cam_soft_pad_floor','cam_soft_pad_rear','cam_soft_pad_top','cam_retention_bar'})
    swept,axis=q.swept_pin(inst,travel=travel)
    hits=[]
    for other,obj in solids.items():
        if other in exclude:continue
        v=q.overlap(swept,obj)
        if v>0.01:hits.append({'blocked_by':other,'volume_mm3':v})
    paths[name]={'travel_mm':travel,'withdrawal_axis':axis,'collisions':hits,'pass':not hits}
report['minimum_clearance_strokes']=paths
report['tile_pin_sequence']={'blocked_pins':[k for k,v in paths.items() if not v['pass']], 'all_blockers_are_feet':all(h['blocked_by'] in ['foot_L','foot_R'] for v in paths.values() for h in v['collisions']), 'required_order':'Install these four tile pins before placing the feet; reverse this order for service.'}

cam_peg=next(i for i in manifest['instances'] if i['instance']=='cam_peg_block_crossbar')
cam_sweep,axis=q.swept_pin(cam_peg,travel=60)
report['correct_60mm_cam_peg_approach']={'withdrawal_axis':axis,'blocked_by_pin_cable_clip_mm3':q.overlap(cam_sweep,solids['pin_cable_clip']),'minimum_12mm_stroke_pass':paths['cam_peg_block_crossbar']['pass'],'interpretation':'60 mm approach reservation collides with later clip pin; 12 mm withdrawal is clear. This is a direction/staging check, not proof that assembly is impossible.'}
peg_origin=np.array(cam_peg['translation_mm'])
# The author cylinder starts at +6 and runs 60 mm toward -X.
author_sw=cq.Solid.makeCylinder(3,60,cq.Vector(*(peg_origin+np.array([12,0,0]))),cq.Vector(-1,0,0))
report['author_peg_sweep_direction']={'actual_installed_head_side':'+X','actual_required_start_side':'+X','author_cylinder_direction':'-X','author_cylinder_x_bounds_mm':[q.bbox(author_sw)[0],q.bbox(author_sw)[3]],'author_sweep_vs_clip_pin_mm3':q.overlap(author_sw,solids['pin_cable_clip'])}

# All declared pitch variants: sample the actual cradle including its dovetail,
# actual bar including its ends, and camera insertion before bar installation.
# These are explicitly finite samples, not a certified continuous sweep.
cr=m.build_cradle()
m.build_pins()
m.build_tube('crossbar_segment_260',m.D['crossbar'],'gantry','crossbar')
report['actual_component_path_samples']={}
for angle in [20,30,40,50,65,70,75]:
    ab=m.build_angle_block(angle)
    scene,_=m.camera_mount_scene(angle,cr,ab,crossbar_hole_x=-20)
    # The actual local row includes -20 for L=260 (-120,-70,-20,...).
    parts_here={k:v.val() for k,v in scene.solids.items()}
    rotation=(angle,0,0)
    normal=np.array([0,-np.sin(np.deg2rad(angle)),np.cos(np.deg2rad(angle))])
    probes=[('retention_bar',np.array([1,0,0]),[0,1,5,15,30,60,100,160],{'retention_bar','pin_ear_left','pin_ear_right'}),('cradle',np.array([1,0,0]),[0,1,5,15,30,60,100,160],{'cradle','retention_bar','pin_ear_left','pin_ear_right','pin_dovetail_lock','soft_pad_floor','soft_pad_rear','soft_pad_top','camera_envelope_nominal','usb_plug_envelope'}),('camera_envelope_nominal',normal,[0,1,5,15,30,60],{'camera_envelope_nominal','retention_bar','soft_pad_top','pin_ear_left','pin_ear_right','usb_plug_envelope'}),('usb_plug_envelope',np.array([1,0,0]),[0,1,5,15,30,60],{'usb_plug_envelope','camera_envelope_nominal'})]
    results=[]
    for moving,direction,samples,exclude in probes:
        hits=[]
        for t in samples:
            moved=parts_here[moving].translate(tuple(t*direction))
            for name,obj in parts_here.items():
                if name in exclude:continue
                v=q.overlap(moved,obj)
                if v>0.01:hits.append({'offset_mm':t,'blocked_by':name,'volume_mm3':v})
        results.append({'part':moving,'direction':direction.tolist(),'sample_offsets_mm':samples,'excluded':sorted(exclude),'collisions':hits,'pass':not hits})
    report['actual_component_path_samples'][str(angle)]=results

(WORK/'cad_round003_acceptance_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({'source_stl_equal':sum(report['source_rebuild']['stl_sha256_equal'].values()),'mesh_negative_control_ok':report['injected_mesh_volume_mismatch']['synthetic_test_only']['ok'],'boolean_negative_control_pass':report['injected_boolean_exception']['pass'],'minimum_stroke_collisions':report['tile_pin_sequence'],'sampled_component_paths_all_pass':all(r['pass'] for group in report['actual_component_path_samples'].values() for r in group),'top_pad_to_bar_gap_mm':report['full_precision_pad_distances']['cam_soft_pad_top']['cam_retention_bar']},indent=2))
