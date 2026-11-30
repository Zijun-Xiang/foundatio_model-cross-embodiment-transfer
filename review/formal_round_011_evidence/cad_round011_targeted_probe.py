"""Targeted FR9-01 regression only: no generator run, pairwise audit or rendering."""
import ast,copy,hashlib,importlib.util,json,pathlib
import cadquery as cq
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round011_snapshot';OLD=W/'cad_round009_snapshot';O=S/'cad/camera_stand/out'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
man=read(O/'assembly_manifest.json');oldman=read(OLD/'cad/camera_stand/out/assembly_manifest.json')
spec=importlib.util.spec_from_file_location('cad11_targeted',S/'cad/camera_stand/build_camera_stand.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base={}
for i in man['instances']:
    part=cq.importers.importStep(str(S/i['step'])).val()
    base[i['instance']]=cq.Workplane().newObject([q.rigid(part,i['rotation_deg_xyz'],i['translation_mm'])[0]])
R={'scope':__doc__,'variants':{}}
for pitch in [65,70,75]:
    # The checker only needs a body map + centres. Swap in the actual alternative
    # angle-block STEP at the unchanged saddle datum, leaving other geometry as a
    # fixture. This is NOT a full mechanical revalidation of the alternative pose.
    sc=m.B.Scene('symmetry_only_fixture');sc.solids=dict(base);sc.instances=copy.deepcopy(man['instances'])
    oldname='cam_angle_block_75deg';name=f'cam_angle_block_{pitch}deg'
    sc.solids.pop(oldname)
    i=next(v for v in sc.instances if v['instance']==oldname)
    part=cq.importers.importStep(str(O/f'step/angle_block_{pitch}deg.step')).val()
    sc.solids[name]=cq.Workplane().newObject([q.rigid(part,i['rotation_deg_xyz'],i['translation_mm'])[0]])
    i['instance']=name;i['part']=f'angle_block_{pitch}deg'
    rep=dict(man['achieved'],pitch_deg=pitch)
    good=m.symmetry_check(sc,rep)
    original=sc.solids[name];b=original.val().BoundingBox()
    cut=cq.Solid.makeBox(15,b.ylen+4,b.zlen+4,cq.Vector(b.xmin-.01,b.ymin-2,b.zmin-2))
    altered=dict(sc.solids);altered[name]=original.cut(cut)
    mutant=m.symmetry_check(sc,rep,solids_override=altered)
    removed={k:v for k,v in sc.solids.items() if k!=name}
    missing=m.symmetry_check(sc,rep,solids_override=removed)
    sc.solids[name+'_duplicate']=original
    ambiguous=m.symmetry_check(sc,rep)
    R['variants'][str(pitch)]={'normal_pass':good['pass'],'resolved':good['instances']['cam_angle_block']['resolved'],
        'normal_fraction':good['instances']['cam_angle_block']['symmetric_fraction'],
        'mutant_pass':mutant['pass'],'mutant_fraction':mutant['instances']['cam_angle_block']['symmetric_fraction'],
        'missing_pass':missing['pass'],'missing_required':missing['missing_required'],
        'ambiguous_pass':ambiguous['pass'],'ambiguous_missing':ambiguous['missing_required']}
    assert good['pass'] and good['instances']['cam_angle_block']['resolved']==name
    assert not mutant['pass'] and mutant['instances']['cam_angle_block']['symmetric_fraction']<.9
    assert not missing['pass'] and 'cam_angle_block' in missing['missing_required']
    assert not ambiguous['pass']
R['unchanged_geometry_evidence']={
    'STLs':{p.name:sha(p)==sha(OLD/'cad/camera_stand/out/stl'/p.name) for p in (O/'stl').glob('*.stl')},
    'assembly_instances_identical':man['instances']==oldman['instances'],
    'BOM_identical':read(O/'bom.json')==read(OLD/'cad/camera_stand/out/bom.json'),
    'parts_manifest_identical':read(O/'parts_manifest.json')==read(OLD/'cad/camera_stand/out/parts_manifest.json'),
    'shared_builder_parameters_identical':{rel:sha(S/rel)==sha(OLD/rel) for rel in ['cad/build_cad.py','cad/detail_parameters.json','cad/design_parameters.json']}}
assert len(R['unchanged_geometry_evidence']['STLs'])==27 and all(R['unchanged_geometry_evidence']['STLs'].values())
assert R['unchanged_geometry_evidence']['assembly_instances_identical'] and R['unchanged_geometry_evidence']['BOM_identical'] and R['unchanged_geometry_evidence']['parts_manifest_identical']
oldtree=ast.parse((OLD/'cad/camera_stand/build_camera_stand.py').read_text(encoding='utf-8'))
newtree=ast.parse((S/'cad/camera_stand/build_camera_stand.py').read_text(encoding='utf-8'))
oldfunctions={x.name:ast.dump(x,include_attributes=False) for x in oldtree.body if isinstance(x,ast.FunctionDef)}
newfunctions={x.name:ast.dump(x,include_attributes=False) for x in newtree.body if isinstance(x,ast.FunctionDef)}
R['changed_functions']=[k for k,v in newfunctions.items() if oldfunctions.get(k)!=v]
assert set(R['changed_functions'])=={'negative_controls','_resolve_instance','mirror_fraction','symmetry_check','main'}
par=read(S/'cad/camera_stand/stand_parameters.json');oldpar=read(OLD/'cad/camera_stand/stand_parameters.json')
note=par['clamp']['note'];par['clamp']['note']=oldpar['clamp']['note']
R['only_parameter_change_is_note']=par==oldpar;assert par==oldpar
R['corrected_note_has_minus7_6']='0.2 x heel - 7.6' in note;assert R['corrected_note_has_minus7_6']
out=read(O/'interference_report.json');h=read(S/'review/claude_handoff.json')
R['published_variants']={k:{'symmetry_pass':v['symmetry_pass'],'resolved':v['symmetry_instances']['cam_angle_block'],
    'axis_hit_y':v['optical_axis_hits_desk_at'][1]} for k,v in out['pitch_variants'].items()}
R['handoff_acknowledges_real_axis_values']=all(x in json.dumps(h['acknowledged']) for x in ['173.4','232.4','288.3'])
assert R['handoff_acknowledges_real_axis_values']
(W/'cad_round011_targeted_results.json').write_text(json.dumps(R,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({k:v for k,v in R.items() if k!='unchanged_geometry_evidence'},indent=2),flush=True)
