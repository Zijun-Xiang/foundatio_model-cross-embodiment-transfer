import datetime,hashlib,json,pathlib,shutil,subprocess
R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer');W=pathlib.Path(__file__).resolve().parent;S=W/'software_round032_snapshot';P=W/'software_round031_snapshot'
assert not S.exists();S.mkdir()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def git(*a):
 p=subprocess.run(['git',*a],cwd=R,capture_output=True,text=True,encoding='utf-8');return {'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
h=json.loads((R/'review/claude_handoff.json').read_text(encoding='utf-8'));assert h['round']==32
decl={}
def flatten(d):
 for k,v in d.items():
  if isinstance(v,dict):flatten(v)
  elif isinstance(v,str) and len(v)==64 and all(x in '0123456789abcdef' for x in v):decl[k]=v
flatten(h['file_sha256']);paths=set(R/p for p in decl)
previous_small=json.loads((W/'software_round031_snapshot_manifest.json').read_text(encoding='utf-8'))
paths.update(R/x['path'] for x in previous_small['files'] if x['path'].startswith('outputs/m3/'))
for folder in ['src','tests','scripts','vendor/lerobot-nexarm/src']:
 paths.update(p for p in (R/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for rel in ['pyproject.toml','review/claude_handoff.json','review/supervisor_formal_round_031.json','references/source_manifest.json','vendor/lerobot-nexarm/pyproject.toml']:paths.add(R/rel)
rep={'captured_start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'repo':str(R),'snapshot':str(S),'head':git('rev-parse','HEAD'),'status':git('status','--short'),'implementation_commit':h['git_commit'],'implementation_diff':git('diff','--exit-code',h['git_commit'],'--','src','tests','scripts','pyproject.toml','cad'),'files':[],'vendor_head':git('-C',str(R/'vendor/lerobot-nexarm'),'rev-parse','HEAD'),'vendor_status':git('-C',str(R/'vendor/lerobot-nexarm'),'status','--short')}
assert rep['implementation_diff']['exit_code']==0 and rep['implementation_diff']['stdout']==''
assert rep['vendor_head']['stdout'].strip()=='1c34c47ad49d139c7d2aa6118d80d2aebb69ecf1' and rep['vendor_status']['stdout']==''
for p in sorted(paths):
 rel=p.relative_to(R);before=sha(p);dst=S/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
 assert sha(dst)==before and sha(p)==before,str(p)
 rep['files'].append({'path':rel.as_posix(),'bytes':p.stat().st_size,'sha256':before})
rep['handoff_hash_matches']={p:sha(S/p)==v for p,v in decl.items()}
changed={'src/nexarm_transfer/train_step.py','tests/test_train_step_guards.py'}
rep['other_software_unchanged_from_round31']={x['path']:sha(S/x['path'])==sha(P/x['path']) for x in rep['files'] if x['path'].startswith(('src/','scripts/','tests/')) and x['path'] not in changed}
old=json.loads((W/'software_round018_snapshot_manifest.json').read_text(encoding='utf-8'))
rep['CAD_readonly_hash_comparison_to_round18']={x['path']:sha(R/x['path'])==x['sha256'] for x in old['files'] if x['path'].startswith('cad/')}
prior=json.loads((W/'software_round030_snapshot_manifest.json').read_text(encoding='utf-8'))
rep['original_round30_final_run_unchanged']={x['path']:sha(R/x['path'])==x['sha256'] for x in prior['files'] if x['path'].startswith(prior['run_rel']+'/')}
rep['captured_end_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(W/'software_round032_snapshot_manifest.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
assert all(all(rep[k].values()) for k in ['handoff_hash_matches','other_software_unchanged_from_round31','CAD_readonly_hash_comparison_to_round18','original_round30_final_run_unchanged'])
print(json.dumps({'files':len(paths),'head':rep['head']['stdout'].strip(),'declared_hashes':len(decl),'all_match':True,'unchanged_software':len(rep['other_software_unchanged_from_round31']),'CAD_hashes_unchanged':len(rep['CAD_readonly_hash_comparison_to_round18']),'prior_run_files_unchanged':len(rep['original_round30_final_run_unchanged']),'handoff_sha256':sha(S/'review/claude_handoff.json')},indent=2))
