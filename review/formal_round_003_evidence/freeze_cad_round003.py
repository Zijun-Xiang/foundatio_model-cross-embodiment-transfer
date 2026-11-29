import datetime, hashlib, json, pathlib, shutil, subprocess

REPO = pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
WORK = pathlib.Path(r'C:\Users\xiang\Documents\Codex\2026-11-28\smolvla-nexarm-supervision\work')
DEST = WORK / 'cad_round003_snapshot'
assert not DEST.exists(), 'Do not overwrite an existing baseline'
DEST.mkdir(parents=True)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def git(*args):
    p = subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, encoding='utf-8')
    return {'exit_code': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}

meta = {'captured_start_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'repo': str(REPO), 'snapshot': str(DEST), 'head': git('rev-parse', 'HEAD'), 'status': git('status', '--short'), 'cad_diff_from_declared_commit': git('diff', '--exit-code', '668c284e77efc39b9bcd6857a44cc97170b1782f', '--', 'cad'), 'files': []}
paths = sorted(p for p in (REPO / 'cad').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
paths += [REPO / p for p in ['review/claude_handoff.json', 'review/codex_to_claude_004.md', 'review/codex_to_claude_005.md', 'review/supervisor_formal_round_001.json', 'references/source_manifest.json', 'references/robot_model_research/source_manifest.json', 'references/robot_model_research/official_imitation_learning/cad_reference/NexArm Baseplate.stp']]
for path in paths:
    rel = path.relative_to(REPO)
    target = DEST / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    before = sha(path)
    shutil.copy2(path, target)
    after = sha(path)
    copied = sha(target)
    assert before == after == copied, str(path)
    meta['files'].append({'path': rel.as_posix(), 'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns, 'sha256': before})
meta['captured_end_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
out = WORK / 'cad_round003_snapshot_manifest.json'
out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps({'manifest':str(out),'snapshot':str(DEST),'head':meta['head']['stdout'].strip(),'files':len(meta['files']),'bytes':sum(p['bytes'] for p in meta['files']),'cad_diff_exit_code':meta['cad_diff_from_declared_commit']['exit_code']}))
