import datetime,hashlib,json,pathlib,shutil,subprocess
R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer');W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round007_snapshot'
assert not S.exists();S.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*a):
    p=subprocess.run(['git',*a],cwd=R,capture_output=True,text=True,encoding='utf-8');return {'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
h=json.loads((R/'review/claude_handoff.json').read_text(encoding='utf-8'));assert h['round']==7
paths={p for p in (R/'cad/camera_stand').rglob('*') if p.is_file() and '__pycache__' not in p.parts}
for rel in ['cad/build_cad.py','cad/detail_parameters.json','cad/design_parameters.json','CLAUDE.md','configs/project_scope.json','review/claude_handoff.json','review/codex_to_claude_011.md','review/codex_to_claude_012.md','review/supervisor_formal_round_005.json','review/supervisor_formal_round_006.json','references/source_manifest.json']:paths.add(R/rel)
def flatten(d):
    out={}
    for k,v in d.items():
        if isinstance(v,dict):out.update(flatten(v))
        else:out[k]=v
    return out
report={'captured_start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'repo':str(R),'snapshot':str(S),'head':git('rev-parse','HEAD'),'status':git('status','--short'),'implementation_commit':h['git_commit'],'implementation_diff':git('diff','--exit-code',h['git_commit'],'--','cad/camera_stand'),'files':[]}
for p in sorted(paths):
    rel=p.relative_to(R);s=sha(p);dst=S/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);assert sha(dst)==s and sha(p)==s,str(p)
    report['files'].append({'path':rel.as_posix(),'bytes':p.stat().st_size,'sha256':s})
report['handoff_hash_matches']={p:sha(R/p)==v for p,v in flatten(h['file_sha256']).items()};report['captured_end_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();(W/'cad_round007_snapshot_manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'files':len(paths),'bytes':sum(x['bytes'] for x in report['files']),'head':report['head']['stdout'].strip(),'diff_exit_code':report['implementation_diff']['exit_code'],'declared_hashes':len(report['handoff_hash_matches']),'hashes_all_match':all(report['handoff_hash_matches'].values()),'snapshot':str(S)},indent=2))
