import datetime, hashlib, json, pathlib, shutil, subprocess
R = pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
W = pathlib.Path(__file__).resolve().parent
S = W / 'software_round026_snapshot'; P = W / 'software_round025_snapshot'
assert not S.exists(); S.mkdir()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*a):
    p = subprocess.run(['git', *a], cwd=R, capture_output=True, text=True, encoding='utf-8')
    return {'exit_code': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
def flatten(d):
    out = {}
    for k, v in d.items(): out.update(flatten(v)) if isinstance(v, dict) else out.update({k: v})
    return out
h = json.loads((R / 'review/claude_handoff.json').read_text(encoding='utf-8')); assert h['round'] == 26
decl = flatten(h['file_sha256']); paths = set()
for folder in ['src', 'tests', 'scripts']:
    paths.update(p for p in (R / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for rel in ['pyproject.toml', 'review/claude_handoff.json', 'review/supervisor_formal_round_025.json'] + list(decl) + [x['log'] for x in h['commands_run'] if 'log' in x]:
    paths.add(R / rel)
for folder in ['outputs/m3/rehearsal_round26','vendor/lerobot-nexarm/src']:
    paths.update(p for p in (R / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
paths.add(R/'references/source_manifest.json')
paths.add(R/'vendor/lerobot-nexarm/pyproject.toml')
rep = {'captured_start_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'repo': str(R), 'snapshot': str(S),
    'head': git('rev-parse', 'HEAD'), 'status': git('status', '--short'), 'implementation_commit': h['git_commit'],
    'implementation_diff': git('diff', '--exit-code', h['git_commit'], '--', 'src', 'tests', 'scripts', 'pyproject.toml', 'cad'), 'files': []}
rep['vendor_head']=git('-C',str(R/'vendor/lerobot-nexarm'),'rev-parse','HEAD')
rep['vendor_status']=git('-C',str(R/'vendor/lerobot-nexarm'),'status','--short')
assert rep['vendor_head']['stdout'].strip()=='1c34c47ad49d139c7d2aa6118d80d2aebb69ecf1' and rep['vendor_status']['stdout']==''
assert rep['implementation_diff']['stdout'] == '' and rep['implementation_diff']['exit_code'] == 0
for p in sorted(paths):
    rel = p.relative_to(R); before = sha(p); dst = S / rel; dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dst); assert sha(dst) == before and sha(p) == before, str(p)
    rep['files'].append({'path': rel.as_posix(), 'bytes': p.stat().st_size, 'sha256': before})
rep['handoff_hash_matches'] = {p: sha(S / p) == v for p, v in decl.items()}
changed = {'src/nexarm_transfer/bundle_recorder.py','src/nexarm_transfer/stats_record.py','src/nexarm_transfer/dataset_check.py','src/nexarm_transfer/reader_load.py','scripts/m3_reader_load_check.py','tests/test_bundle_recorder.py','tests/test_reader_load.py'}
rep['other_software_unchanged_from_round25'] = {x['path']: sha(S / x['path']) == sha(P / x['path']) for x in rep['files']
    if x['path'].startswith(('src/', 'scripts/', 'tests/')) and x['path'] not in changed}
old = json.loads((W / 'software_round018_snapshot_manifest.json').read_text(encoding='utf-8'))
rep['CAD_readonly_hash_comparison_to_round18'] = {x['path']: sha(R / x['path']) == x['sha256'] for x in old['files'] if x['path'].startswith('cad/')}
rep['captured_end_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
(W / 'software_round026_snapshot_manifest.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')
assert all(rep['handoff_hash_matches'].values()) and all(rep['other_software_unchanged_from_round25'].values()) and all(rep['CAD_readonly_hash_comparison_to_round18'].values())
print(json.dumps({'files': len(paths), 'head': rep['head']['stdout'].strip(), 'declared_hashes': len(decl),
    'hashes_all_match': True, 'unchanged_software': len(rep['other_software_unchanged_from_round25']),
    'CAD_hashes_unchanged': len(rep['CAD_readonly_hash_comparison_to_round18']), 'handoff_sha256': sha(S / 'review/claude_handoff.json')}, indent=2))
