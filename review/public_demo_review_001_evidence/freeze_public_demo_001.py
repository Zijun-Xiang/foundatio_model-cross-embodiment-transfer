import datetime, hashlib, json, pathlib, shutil, subprocess
R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
W=pathlib.Path(__file__).resolve().parent; S=W/'public_demo_001_snapshot'; assert not S.exists(); S.mkdir()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def git(cwd,*args):
    p=subprocess.run(['git',*args],cwd=cwd,capture_output=True,text=True,encoding='utf-8')
    return {'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
h=read(R/'review/codex_public_demo_handoff_001.json'); a=read(R/h['dataset_audit']); am=read(R/h['run']/'artifact_manifest.json')
paths={R/p for p in h['file_sha256']}; paths.add(R/'review/codex_public_demo_handoff_001.json')
paths.update(R/h['run']/p for p in am)
paths.update(R/a['subset_root']/x['path'] for x in a['files'])
vendor=R/'vendor/lerobot-nexarm'
paths.update(p for p in (vendor/'src/lerobot').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
rep={'captured_start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'repo':str(R),'snapshot':str(S),
     'head':git(R,'rev-parse','HEAD'),'status':git(R,'status','--short'),
     'vendor_head':git(vendor,'rev-parse','HEAD'),'vendor_status':git(vendor,'status','--short'),'files':[]}
assert rep['vendor_head']['stdout'].strip()==h['vendor_head']
for p in sorted(paths):
    rel=p.relative_to(R); x=sha(p); dst=S/rel; dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,dst); assert sha(dst)==x and sha(p)==x,str(p)
    rep['files'].append({'path':rel.as_posix(),'sha256':x,'bytes':p.stat().st_size})
rep['handoff_hash_matches']={p:sha(S/p)==v for p,v in h['file_sha256'].items()}
rep['artifact_hash_and_size_matches']={p:sha(S/h['run']/p)==v['sha256'] and (S/h['run']/p).stat().st_size==v['bytes'] for p,v in am.items()}
rep['dataset_hash_size_LFS_matches']={x['path']:sha(S/a['subset_root']/x['path'])==x['sha256'] and (S/a['subset_root']/x['path']).stat().st_size==x['bytes'] and (x['lfs_sha256'] is None or x['lfs_sha256']==x['sha256']) for x in a['files']}
assert all(rep['handoff_hash_matches'].values()) and all(rep['artifact_hash_and_size_matches'].values()) and all(rep['dataset_hash_size_LFS_matches'].values())
rep['captured_end_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(W/'public_demo_001_snapshot_manifest.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({'files':len(paths),'total_bytes':sum(x['bytes'] for x in rep['files']),'handoff_hashes':len(rep['handoff_hash_matches']),
 'artifact_files':len(am),'data_files':len(a['files']),'all_match':True,'vendor_head':rep['vendor_head']['stdout'].strip(),
 'vendor_status':rep['vendor_status']['stdout'],'handoff_sha256':sha(S/'review/codex_public_demo_handoff_001.json')},indent=2))
