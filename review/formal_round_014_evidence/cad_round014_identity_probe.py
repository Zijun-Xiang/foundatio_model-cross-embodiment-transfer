import ast,hashlib,json,pathlib
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round014_snapshot';P=W/'cad_round011_snapshot';R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def diffs(a,b,at=''):
    if isinstance(a,dict) and isinstance(b,dict):
        out=[]
        for k in sorted(set(a)|set(b)):
            if k not in a or k not in b:out.append({'path':at+'.'+k,'before':a.get(k),'after':b.get(k)})
            else:out+=diffs(a[k],b[k],at+'.'+k)
        return out
    return [] if a==b else [{'path':at,'before':a,'after':b}]
new={p.name:p for p in (S/'cad/camera_stand/out/stl').glob('*.stl')};old={p.name:p for p in (P/'cad/camera_stand/out/stl').glob('*.stl')}
result={'scope':'Identity and pose comparison only; not root rendering acceptance','stl_unchanged_vs_round11':[n for n in sorted(new.keys()&old.keys()) if sha(new[n])==sha(old[n])],'stl_changed_vs_round11':[n for n in sorted(new.keys()&old.keys()) if sha(new[n])!=sha(old[n])],'stl_added_vs_round11':sorted(new.keys()-old.keys()),'shared_sources_unchanged':{n:sha(S/n)==sha(P/n) for n in ['cad/build_cad.py','cad/detail_parameters.json','cad/design_parameters.json']}}
param='cad/camera_stand/stand_parameters.json';result['parameter_differences']=diffs(read(P/param),read(S/param))
src='cad/camera_stand/build_camera_stand.py'
def functions(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text(encoding='utf-8')).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
of,nf=functions(P/src),functions(S/src)
result['functions_changed']=[n for n in sorted(of.keys()&nf.keys()) if of[n]!=nf[n]];result['functions_added']=sorted(nf.keys()-of.keys())
man=read(S/'cad/camera_stand/out/assembly_manifest.json');im={i['instance']:i for i in man['instances']};pm={i['instance']:i for i in read(P/'cad/camera_stand/out/assembly_manifest.json')['instances']}
result['noncamera_transforms']={n:{'part_same':i['part']==pm[n]['part'],'rotation_same':i['rotation_deg_xyz']==pm[n]['rotation_deg_xyz'],'delta_translation_mm':[a-b for a,b in zip(i['translation_mm'],pm[n]['translation_mm'])]} for n,i in im.items() if n in pm and not n.startswith('cam_')}
root_path=R/'simulation/angle_candidates/assembly_45deg.json'
if root_path.exists():
    rm={i['instance']:i for i in read(root_path)['instances']}
    rows={n:{'part_same':i['part']==rm[n]['part'],'rotation_same':i['rotation_deg_xyz']==rm[n]['rotation_deg_xyz'],'delta_translation_mm':[a-b for a,b in zip(i['translation_mm'],rm[n]['translation_mm'])]} for n,i in im.items() if n in rm}
    result['root_derived45_pose_comparison']={'source_sha256':sha(root_path),'rows':rows,'note':'Root candidate is in its source 600 mm world frame; main applies +Y200 layout separately. Difference of geometric centre vs front optical plane is not a body pose change.'}
(W/'cad_round014_identity_results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['parameter_differences','noncamera_transforms','root_derived45_pose_comparison']},indent=2))
if 'root_derived45_pose_comparison' in result:
    print(json.dumps({'root45_common':len(rows),'non_desk_all_same_plus_y200':all(v['part_same'] and v['rotation_same'] and max(abs(x-y) for x,y in zip(v['delta_translation_mm'],[0,200,0]))<1e-8 for k,v in rows.items() if k!='desk_nominal_reference')},indent=2))
