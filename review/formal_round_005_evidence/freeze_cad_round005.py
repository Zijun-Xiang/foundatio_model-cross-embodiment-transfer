import datetime,hashlib,json,pathlib,shutil,subprocess
R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
W=pathlib.Path(__file__).resolve().parent
S=W/'cad_round005_snapshot'
assert not S.exists()
S.mkdir()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def git(*a):
    p=subprocess.run(['git',*a],cwd=R,capture_output=True,text=True,encoding='utf-8')
    return {'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
h=json.loads((R/'review/claude_handoff.json').read_text(encoding='utf-8'))
assert h['round']==5
matches={p:sha(R/p)==v for p,v in h['file_sha256'].items()}
assert all(matches.values()),matches
paths=sorted(p for p in (R/'cad').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
paths += [R/p for p in ['review/claude_handoff.json','review/codex_to_claude_005.md','review/codex_to_claude_006.md','review/codex_to_claude_007.md','review/codex_to_claude_008.md','review/supervisor_formal_round_003.json','references/user_measurements/measurements.json','references/source_manifest.json','references/robot_model_research/source_manifest.json','references/robot_model_research/official_imitation_learning/cad_reference/NexArm Baseplate.stp']]
meta={'captured_start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'repo':str(R),'snapshot':str(S),'head':git('rev-parse','HEAD'),'status':git('status','--short'),'declared_commit_at_capture':h['git_commit'],'handoff_sha_matches':matches,'files':[]}
for p in paths:
    rel=p.relative_to(R);target=S/rel;target.parent.mkdir(parents=True,exist_ok=True)
    before=sha(p);shutil.copy2(p,target)
    assert sha(p)==before==sha(target),str(p)
    meta['files'].append({'path':rel.as_posix(),'bytes':p.stat().st_size,'sha256':before})
meta['captured_end_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(W/'cad_round005_snapshot_manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'files':len(paths),'bytes':sum(e['bytes'] for e in meta['files']),'head':meta['head']['stdout'].strip(),'declared_commit':h['git_commit'],'all_9_declared_hashes_match':all(matches.values())},indent=2))
