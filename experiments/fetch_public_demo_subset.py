"""Fetch only three pinned public demonstration episodes, with byte/hash checks."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = 'lerobot/svla_so100_pickplace'
REVISION = '87169e502b742f989b96c952bff7af55e248d467'
DEST = ROOT/'data/public/svla_so100_pickplace_v21_subset'
AUDIT = ROOT/'references/public_dataset_audit'
EPISODES = [0, 1, 10]


def request_json(url):
    with urllib.request.urlopen(url, timeout=45) as response:
        return json.load(response)


def main():
    api = f'https://huggingface.co/api/datasets/{REPO}'
    info = request_json(f'{api}/revision/{REVISION}')
    if info['sha'] != REVISION or info.get('private') or info.get('gated'):
        raise RuntimeError('Pinned public dataset identity changed')
    license_name = info.get('cardData', {}).get('license')
    if license_name != 'apache-2.0':
        raise RuntimeError('Unexpected license metadata')
    listing = request_json(f'{api}/tree/{REVISION}?recursive=true&limit=1000')
    selected = {'README.md', 'meta/info.json', 'meta/tasks.jsonl', 'meta/episodes.jsonl'}
    for ep in EPISODES:
        selected.add(f'data/chunk-000/episode_{ep:06d}.parquet')
        for camera in ['top', 'wrist']:
            selected.add(f'videos/chunk-000/observation.images.{camera}/episode_{ep:06d}.mp4')
    entries = {e['path']: e for e in listing if e['type'] == 'file' and e['path'] in selected}
    if set(entries) != selected:
        raise RuntimeError('Missing explicitly selected dataset file')
    expected = sum(e['size'] for e in entries.values())
    if expected > 40_000_000:
        raise RuntimeError('Subset exceeds the 40 MB download cap')
    DEST.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    files = []
    for name, entry in sorted(entries.items()):
        target = DEST/name
        if target.exists():
            raise FileExistsError(f'Preserve existing dataset; inspect before retrying: {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}'
        count = 0
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=90) as response, target.open('xb') as out:
            while chunk := response.read(1024*1024):
                count += len(chunk)
                if count > entry['size']:
                    raise RuntimeError('Download exceeded declared length')
                digest.update(chunk)
                out.write(chunk)
        if count != entry['size'] or target.stat().st_size != entry['size']:
            raise RuntimeError('Incomplete download')
        lfs_hash = entry.get('lfs', {}).get('oid')
        if lfs_hash and lfs_hash != digest.hexdigest():
            raise RuntimeError('LFS SHA256 mismatch')
        files.append({'path': name, 'bytes': count, 'sha256': digest.hexdigest(), 'lfs_sha256': lfs_hash})
        print(json.dumps({'downloaded': name, 'bytes': count}), flush=True)
    record = {
        'repo_id': REPO, 'revision': REVISION, 'license_from_pinned_card': license_name,
        'source_url': f'https://huggingface.co/datasets/{REPO}/tree/{REVISION}',
        'subset_root': DEST.relative_to(ROOT).as_posix(),
        'upstream_total_bytes': sum(e.get('size', 0) for e in listing),
        'selected_expected_bytes': expected, 'actual_bytes': sum(f['bytes'] for f in files),
        'episodes': EPISODES, 'train_episodes': [0, 1], 'diagnostic_holdout_episodes': [10],
        'files': files,
        'statistics_policy': 'Recompute state/action statistics from episodes 0 and 1 only; upstream aggregate statistics not downloaded or used.',
        'limits': ['SO100 six-dimensional source-domain demonstration subset, not NexArm data',
                   'No claim that this data is absent from base-model pretraining',
                   'Episode10 is held out from this diagnostic fine-tuning only; not a task benchmark',
                   'No source-native joint values mapped to physical NexArm commands'],
    }
    (AUDIT/'svla_so100_pickplace_subset.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'files': len(files), 'actual_bytes': record['actual_bytes'], 'audit': str(AUDIT)}, indent=2))


if __name__ == '__main__':
    main()
