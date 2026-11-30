import datetime,hashlib,json,pathlib,shutil,subprocess
R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer');W=pathlib.Path(__file__).resolve().parent;S=W/'software_round019_snapshot';P=W/'software_round018_snapshot'
assert not S.exists();S.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*a):
    p=subprocess.run(['git',*a],cwd=R,capture_output=True,text=True,encoding='utf-8');return {'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
def flatten(d):
    out={}
    for k,v in d.items():out.update(flatten(v)) if isinstance(v,dict) else out.update({k:v})
    return out
h=json.loads((R/'review/claude_handoff.json').read_text(encoding='utf-8'));assert h['round']==19
decl=flatten(h['file_sha256']);paths=set()
for folder in ['src','tests','scripts']:paths.update(p for p in (R/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for rel in ['pyproject.toml','review/claude_handoff.json','review/supervisor_formal_round_018.json']+list(decl)+[x['log'] for x in h['commands_run'] if 'log' in x]:paths.add(R/rel)
report={'captured_start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'repo':str(R),'snapshot':str(S),'head':git('rev-parse','HEAD'),'status':git('status','--short'),'implementation_commit':h['git_commit'],'implementation_diff':git('diff','--exit-code',h['git_commit'],'--','src','tests','scripts','pyproject.toml','cad'),'files':[]}
assert report['implementation_diff']['stdout']==''
for p in sorted(paths):
    rel=p.relative_to(R);s=sha(p);dst=S/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);assert sha(dst)==s and sha(p)==s,str(p)
    report['files'].append({'path':rel.as_posix(),'bytes':p.stat().st_size,'sha256':s})
report['handoff_hash_matches']={p:sha(S/p)==v for p,v in decl.items()}
report['unchanged_software_except_capture_tests']={x['path']:sha(S/x['path'])==sha(P/x['path']) for x in report['files'] if x['path'].startswith(('src/','scripts/','tests/')) and x['path'] not in ['src/nexarm_transfer/capture.py','tests/test_capture.py']}
old=json.loads((W/'software_round018_snapshot_manifest.json').read_text(encoding='utf-8'))
report['CAD_readonly_hash_comparison_to_round18']={x['path']:sha(R/x['path'])==x['sha256'] for x in old['files'] if x['path'].startswith('cad/')}
report['captured_end_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();(W/'software_round019_snapshot_manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
assert all(report['handoff_hash_matches'].values()) and all(report['unchanged_software_except_capture_tests'].values()) and all(report['CAD_readonly_hash_comparison_to_round18'].values())
print(json.dumps({'files':len(paths),'head':report['head']['stdout'].strip(),'source_hash_count':len(decl),'hashes_all_match':all(report['handoff_hash_matches'].values()),'other_software_unchanged':len(report['unchanged_software_except_capture_tests']),'CAD_files_unchanged':len(report['CAD_readonly_hash_comparison_to_round18']),'handoff_sha256':sha(S/'review/claude_handoff.json')},indent=2))
