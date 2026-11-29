"""Probe the actual symmetry checker with a missing/misnamed required body. Offline/in-memory only."""
import importlib.util,json,pathlib
import cadquery as cq
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round009_snapshot';O=S/'cad/camera_stand/out'
man=json.loads((O/'assembly_manifest.json').read_text(encoding='utf-8'))
spec=importlib.util.spec_from_file_location('cad9_symmetry_probe',S/'cad/camera_stand/build_camera_stand.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
sc=m.B.Scene('review_only');sc.instances=man['instances']
for i in sc.instances:
    p=cq.importers.importStep(str(S/i['step'])).val()
    s=q.rigid(p,i['rotation_deg_xyz'],i['translation_mm'])[0]
    sc.solids[i['instance']]=cq.Workplane().newObject([s])
baseline=m.symmetry_check(sc,man['achieved'])
name='cam_angle_block_75deg';original=sc.solids[name]
# Cut an entire 15 mm strip from one side of the actual angle block, leaving a
# visibly asymmetric volume without adding material that could collide elsewhere.
b=original.val().BoundingBox()
cut=cq.Solid.makeBox(15,b.ylen+4,b.zlen+4,cq.Vector(b.xmin-0.01,b.ymin-2,b.zmin-2))
sc.solids[name]=original.cut(cut)
mutated=m.symmetry_check(sc,man['achieved'])
actual=sc.solids[name].val();fraction=q.overlap(actual,actual.mirror('YZ',(450,0,0)))/actual.Volume()
R={'baseline_pass':baseline['pass'],'baseline_checked_names':list(baseline['instances']),
    'actual_instance':name,'configured_name':'cam_angle_block','mutant_actual_symmetric_fraction':fraction,
    'mutant_checker_pass':mutated['pass'],'mutant_checked_names':list(mutated['instances']),
    'note':'The shipped angle block is symmetric (independent STEP test passed). This confirms a non-blocking regression-check omission, not an asymmetric delivered part.'}
assert baseline['pass'] and mutated['pass'] and fraction<.9 and name not in mutated['instances']
(W/'cad_round009_symmetry_control.json').write_text(json.dumps(R,indent=2),encoding='utf-8')
print(json.dumps(R,indent=2))
