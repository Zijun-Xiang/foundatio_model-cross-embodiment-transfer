import datetime,hashlib,json,pathlib,shutil,subprocess
R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer');W=pathlib.Path(__file__).resolve().parent;S=W/'software_round006_snapshot'
assert not S.exists();S.mkdir()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def git(*a):
    p=subprocess.run(['git',*a],cwd=R,capture_output=True,text=True,encoding='utf-8');return {'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
h=json.loads((R/'review/claude_handoff.json').read_text(encoding='utf-8'));assert h['round']==6
paths=set()
for folder in ['src','tests','scripts']:
    paths.update(p for p in (R/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for rel in ['pyproject.toml','CLAUDE.md','configs/project_scope.json','review/claude_handoff.json','review/codex_to_claude_011.md','review/supervisor_formal_round_004.json','references/source_manifest.json']+list(h['evidence_files'])+list(h['file_sha256']):paths.add(R/rel)
run=R/'outputs/m0/smolvla_runs/20261129T002340_34ded8ef';paths.update(p for p in run.rglob('*') if p.is_file())
report={'captured_start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'repo':str(R),'snapshot':str(S),'head':git('rev-parse','HEAD'),'status':git('status','--short'),'implementation_commit':h['git_commit'],'implementation_diff':git('diff','--exit-code',h['git_commit'],'--','src','tests','scripts','pyproject.toml'),'files':[]}
for p in sorted(paths):
    rel=p.relative_to(R);s=sha(p);copied=p.stat().st_size<=8*1024*1024
    if copied:
        dst=S/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);assert sha(dst)==s and sha(p)==s,str(p)
    report['files'].append({'path':rel.as_posix(),'bytes':p.stat().st_size,'sha256':s,'copied':copied})
report['handoff_hash_matches']={p:sha(R/p)==v for p,v in h['file_sha256'].items()};report['evidence_hash_matches']={p:sha(R/p)==v for p,v in h['evidence_files'].items()};report['captured_end_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(W/'software_round006_snapshot_manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'files':len(paths),'copied':sum(e['copied'] for e in report['files']),'head':report['head']['stdout'].strip(),'implementation_diff_exit_code':report['implementation_diff']['exit_code'],'handoff_sha_matches':report['handoff_hash_matches'],'evidence_sha_matches':report['evidence_hash_matches']},indent=2))
