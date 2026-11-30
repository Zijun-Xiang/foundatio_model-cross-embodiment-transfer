"""Finite Round20 record binding review, synthetic 4x10 rows only; no model/device/network."""
import hashlib, json, math, pathlib, shutil, subprocess, sys
W = pathlib.Path(__file__).resolve().parent
S = W / 'software_round020_snapshot'; D = W / 'software_round020_record_cases_v2'
assert not D.exists(); D.mkdir()
sys.path.insert(0, str(S / 'src'))
from nexarm_transfer.synthetic_dataset import write_synthetic_v3_dataset
from nexarm_transfer.stats_record import RECORD_REL_PATH, write_stats_record, sha256_file
from nexarm_transfer.dataset_check import check_dataset
import nexarm_transfer.stats_record as module
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p, v): p.write_text(json.dumps(v), encoding='utf-8')
def safe(v):
    if isinstance(v, float) and not math.isfinite(v): return repr(v)
    if isinstance(v, dict): return {k:safe(x) for k,x in v.items()}
    if isinstance(v, (tuple,list)): return [safe(x) for x in v]
    return v
def clone(name):
    p = D / name; shutil.copytree(D / 'baseline', p); return p
def record_mutation(p, fn):
    rec = load(p / RECORD_REL_PATH); fn(rec); save(p / RECORD_REL_PATH, rec)
def rebind_stats_sha(p):
    record_mutation(p, lambda rec: rec['stats_file'].update(sha256=sha256_file(p / 'meta/stats.json')))
def check(p):
    try: return {'returned': check_dataset(p).as_dict()}
    except Exception as e: return {'exception': type(e).__name__, 'message': str(e)}
r = {'scope': __doc__, 'imported_module': str(pathlib.Path(module.__file__).resolve()),
     'module_sha256': sha256_file(pathlib.Path(module.__file__)), 'cases': {}, 'cli': {}}
assert pathlib.Path(module.__file__).resolve() == (S / 'src/nexarm_transfer/stats_record.py').resolve()
write_synthetic_v3_dataset(D / 'baseline')
p = clone('missing_record'); (p / RECORD_REL_PATH).unlink()
p = clone('wrong_inventory')
def inventory(rec):
    rec['data_files'][0].update(rows=9999, episodes_present=[999], rows_contributing=0, contributes=False)
record_mutation(p, inventory)
p = clone('wrong_generator_declaration')
record_mutation(p, lambda rec: rec['generator'].update(module_sha256='not-a-sha256', git_commit='not-a-commit', parameters={'stats_from': 'all', 'synthetic': True}))
p = clone('count_missing')
st = load(p / 'meta/stats.json')
for k in ['observation.state', 'action']: st[k].pop('count')
save(p / 'meta/stats.json', st); rebind_stats_sha(p)
p = clone('wrong_count_control')
st = load(p / 'meta/stats.json'); st['action']['count'] = [29]
save(p / 'meta/stats.json', st); rebind_stats_sha(p)
p = clone('changed_data_control')
f = p / 'data/chunk-000/file-000.parquet'; data = pq.read_table(f).to_pydict(); data['action'][3][0] += 1.
pq.write_table(pa.table(data), f)
p = clone('changed_stats_control')
st = load(p / 'meta/stats.json'); st['action']['mean'][0] += 5.
save(p / 'meta/stats.json', st)
write_synthetic_v3_dataset(D / 'honest_all_control', stats_from='all')

# Known equal-statistics ambiguity from FR12-05: actual computation uses held-out episodes2/3 (20 rows).
# Train episodes0/1 also contain20 rows of identical values, including an identical count field.
# Preserve the honest validation declaration, then create a new train claim via the public record writer.
# No values/data files are changed. This is a valid train-compatible normalizer, but cannot prove its creation history.
def equal_episode_values(ctx):
    for key in ['observation.state', 'action']:
        first = ctx['rows'][key][:10]
        ctx['rows'][key] = [list(v) for _ in range(4) for v in first]
p = D / 'identical_values_relabelled_train'
write_synthetic_v3_dataset(p, train=(0,1), mutate=equal_episode_values, record=False)
table = pq.read_table(p / 'data/chunk-000/file-000.parquet').to_pydict()
selection = np.isin(np.asarray(table['episode_index']), [2,3])
heldout_stats = {}
for k in ['observation.state', 'action']:
    a = np.asarray(table[k], dtype=np.float64)[selection]
    heldout_stats[k] = {'mean': a.mean(axis=0).tolist(), 'std': a.std(axis=0).tolist(),
        'min': a.min(axis=0).tolist(), 'max': a.max(axis=0).tolist(), 'count': [int(a.shape[0])]}
save(p / 'meta/stats.json', heldout_stats)
write_stats_record(p, [2,3], 'val', 'independent_heldout_statistics', None, {'actual_episodes': [2,3], 'synthetic': True})
honest = check(p); honest_rec = load(p / RECORD_REL_PATH)
before = {rel: sha256_file(p / rel) for rel in ['meta/stats.json', 'data/chunk-000/file-000.parquet']}
write_stats_record(p, [0,1], 'train', 'independent_review_record_only', None,
                   {'actual_stats_computation': 'validation episodes2/3 20 rows', 'record_claim': 'train episodes0/1 20 rows', 'synthetic': True})
after = {rel: sha256_file(p / rel) for rel in before}
r['identical_history_control'] = {'actual_call': 'independent numpy float64 stats over episode_index in [2,3]; all four episodes have identical vector values',
    'honest_validation_report': honest, 'honest_record': honest_rec, 'data_and_stats_before': before,
    'data_and_stats_after': after, 'unchanged': before == after, 'rewritten_record': load(p / RECORD_REL_PATH)}
assert before == after
for p in sorted(D.iterdir()):
    if p.is_dir(): r['cases'][p.name] = check(p)
for name in ['baseline', 'wrong_inventory', 'count_missing', 'wrong_count_control', 'changed_data_control', 'identical_values_relabelled_train']:
    p = subprocess.run([sys.executable, str(S / 'scripts/m3_dataset_check.py'), '--root', str(D / name), '--fps', '20'],
                       capture_output=True, text=True, encoding='utf-8', timeout=30)
    r['cli'][name] = {'exit_code': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
assert r['cases']['baseline']['returned']['passed']
assert r['cases']['missing_record']['returned']['passed'] and r['cases']['missing_record']['returned']['metrics']['stats_record'] == 'absent'
for name in ['changed_data_control', 'changed_stats_control', 'wrong_count_control', 'honest_all_control']:
    assert not r['cases'][name]['returned']['passed'], name
for name in ['wrong_inventory', 'count_missing', 'wrong_generator_declaration', 'identical_values_relabelled_train']:
    assert r['cases'][name]['returned']['passed'], name
    assert r['cases'][name]['returned']['metrics']['stats_provenance'] == 'train_only_bound_record_recomputed'
assert not honest['returned']['passed'] and 'stats_record_split_matches_info' in honest['returned']['failures']
assert r['cli']['wrong_inventory']['exit_code'] == 0 and r['cli']['count_missing']['exit_code'] == 0
assert r['cli']['changed_data_control']['exit_code'] == 1 and r['cli']['wrong_count_control']['exit_code'] == 1
r = safe(r)
(W / 'software_round020_independent_results.json').write_text(json.dumps(r, indent=2, allow_nan=False), encoding='utf-8')
print(json.dumps({'passed': {k: v.get('returned', {}).get('passed', v) for k,v in r['cases'].items()},
    'cli_exit': {k:v['exit_code'] for k,v in r['cli'].items()},
    'identical_data_stats_unchanged': before == after}, indent=2))
