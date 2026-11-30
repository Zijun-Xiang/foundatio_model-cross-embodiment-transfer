import ast,hashlib,json,pathlib
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round018_snapshot';P=W/'cad_round017_snapshot'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class MaskStrings(ast.NodeTransformer):
    def visit_Constant(self,node):
        return ast.copy_location(ast.Constant(value='<string>'),node) if isinstance(node.value,str) else node
def body(p):return ast.dump(MaskStrings().visit(ast.parse(p.read_text(encoding='utf-8-sig'))),include_attributes=False)
parts=list((S/'cad/camera_stand/out/stl').glob('*.stl'))
same={p.name:sha(p)==sha(P/'cad/camera_stand/out/stl'/p.name) for p in parts}
a=read(S/'cad/camera_stand/out/assembly_manifest.json');b=read(P/'cad/camera_stand/out/assembly_manifest.json')
pose=lambda m:[{k:i[k] for k in ['instance','part','translation_mm','rotation_deg_xyz']} for i in m['instances']]
builders={p:body(S/p)==body(P/p) for p in ['cad/build_cad.py','cad/camera_stand/build_camera_stand.py']}
des=read(S/'cad/design_parameters.json');note=next(x['note'] for x in read(S/'cad/camera_stand/out/assembly_sequence.json')['steps'] if x['step']==9)
r={'stl_count':len(parts),'all_STL_unchanged':all(same.values()),'stl_hash_matches':same,'all27_instance_poses_unchanged':pose(a)==pose(b),'builder_AST_equal_ignoring_string_constants':builders,'stand_parameters_unchanged':sha(S/'cad/camera_stand/stand_parameters.json')==sha(P/'cad/camera_stand/stand_parameters.json'),'robot_layout_wording':des['robot_layout']['base_orientation'],'sequence_step9_note':note,'scope':'Targeted metadata/identity only; no CAD builds or geometric tests.'}
assert r['all_STL_unchanged'] and r['all27_instance_poses_unchanged'] and all(builders.values()) and r['stand_parameters_unchanged']
assert 'ear notch' in note and '0.2' in note and '0.5' in note
(W/'software_round018_metadata_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({k:v for k,v in r.items() if k!='stl_hash_matches'},indent=2))
