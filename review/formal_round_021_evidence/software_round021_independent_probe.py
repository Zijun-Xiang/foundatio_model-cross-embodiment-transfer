"""Limited FR20 closure replay on newly generated version2 records, including each declared inventory entry."""
import copy, json, pathlib, shutil, subprocess, sys
import numpy as np
import pyarrow.parquet as pq
W=pathlib.Path(__file__).resolve().parent; S=W/'software_round021_snapshot'; D=W/'software_round021_record_cases'
assert not D.exists();D.mkdir();sys.path.insert(0,str(S/'src'))
from nexarm_transfer.synthetic_dataset import write_synthetic_v3_dataset
from nexarm_transfer.stats_record import RECORD_REL_PATH,write_stats_record,sha256_file
from nexarm_transfer.dataset_check import check_dataset
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v),encoding='utf-8')
def clone(name):p=D/name;shutil.copytree(D/'baseline',p);return p
def mutate(p,fn):r=load(p/RECORD_REL_PATH);fn(r);save(p/RECORD_REL_PATH,r)
def rebindsha(p):mutate(p,lambda r:r['stats_file'].update(sha256=sha256_file(p/'meta/stats.json')))
r={'scope':__doc__,'cases':{},'cli':{}}
write_synthetic_v3_dataset(D/'baseline');assert load(D/'baseline'/RECORD_REL_PATH)['record_version']==2
p=clone('missing_record');(p/RECORD_REL_PATH).unlink()
bad={'rows':9999,'episodes_present':[999],'rows_contributing':0,'contributes':False}
for k,v in bad.items():
    p=clone('inventory_'+k);mutate(p,lambda r,k=k,v=v:r['data_files'][0].update({k:v}))
p=clone('wrong_inventory');mutate(p,lambda r:r['data_files'][0].update(bad))
p=clone('count_missing');st=load(p/'meta/stats.json')
for k in ['observation.state','action']:st[k].pop('count')
save(p/'meta/stats.json',st);rebindsha(p)
p=clone('wrong_count');st=load(p/'meta/stats.json');st['action']['count']=[29];save(p/'meta/stats.json',st);rebindsha(p)
p=clone('wrong_generator');mutate(p,lambda r:r['generator'].update(module_sha256='not-a-sha256',git_commit='not-a-commit'))

# Each data_files entry asserts inventory. A duplicate path must not allow the first entry's assertion to be silently overwritten.
for label,bad_first in [('duplicate_wrong_first',True),('duplicate_wrong_last',False)]:
    p=clone(label)
    def duplicate(r,bad_first=bad_first):
        good=copy.deepcopy(r['data_files'][0]);wrong=copy.deepcopy(good);wrong.update(bad)
        r['data_files']=[wrong,good] if bad_first else [good,wrong]
    mutate(p,duplicate)
p=clone('metadata_reencoded');save(p/'meta/info.json',load(p/'meta/info.json'))
# Explicit whitespace change makes a semantically identical metadata file a different artifact.
(p/'meta/info.json').write_text(json.dumps(load(p/'meta/info.json'),indent=3),encoding='utf-8')
p=clone('missing_session_file_rebound');(p/'meta/nexarm_splits.json').unlink()
write_stats_record(p,[0,1,2],'train','independent_review_record',None,{'synthetic':True})

def same(ctx):
    for k in ['observation.state','action']:
        base=ctx['rows'][k][:10];ctx['rows'][k]=[list(x) for _ in range(4) for x in base]
p=D/'identical_values_relabelled_train';write_synthetic_v3_dataset(p,train=(0,1),mutate=same,record=False)
t=pq.read_table(p/'data/chunk-000/file-000.parquet').to_pydict();sel=np.isin(t['episode_index'],[2,3]);st={}
for k in ['observation.state','action']:
    a=np.asarray(t[k],dtype=np.float64)[sel]
    st[k]={'mean':a.mean(0).tolist(),'std':a.std(0).tolist(),'min':a.min(0).tolist(),'max':a.max(0).tolist(),'count':[len(a)]}
save(p/'meta/stats.json',st);write_stats_record(p,[2,3],'val','independent_heldout_calculator',None,{'actual_episodes':[2,3]})
honest=check_dataset(p).as_dict();before={n:sha256_file(p/n) for n in ['meta/stats.json','data/chunk-000/file-000.parquet']}
write_stats_record(p,[0,1],'train','independent_record_writer',None,{'actual_episodes_used_for_stats':[2,3],'declared_subset':[0,1]})
after={n:sha256_file(p/n) for n in before};assert before==after
r['history_control']={'honest_val':honest,'data_stats_before':before,'data_stats_after':after}
for p in sorted(D.iterdir()):
    if p.is_dir():r['cases'][p.name]=check_dataset(p).as_dict()
for name in ['baseline','wrong_inventory','count_missing','duplicate_wrong_first','duplicate_wrong_last','missing_session_file_rebound','identical_values_relabelled_train']:
    p=subprocess.run([sys.executable,str(S/'scripts/m3_dataset_check.py'),'--root',str(D/name),'--fps','20'],capture_output=True,text=True,encoding='utf-8',timeout=30)
    r['cli'][name]={'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
assert r['cases']['baseline']['passed'] and r['cases']['missing_record']['passed']
for n in ['wrong_inventory',*['inventory_'+k for k in bad]]:
    assert not r['cases'][n]['passed'] and 'stats_record_inventory_bound' in r['cases'][n]['failures']
    assert r['cases'][n]['checks']['stats_record_version_supported'] and r['cases'][n]['checks']['stats_record_data_files_bound']
assert 'stats_record_count_present_and_matches' in r['cases']['count_missing']['failures'] and r['cli']['count_missing']['exit_code']==1
assert not r['cases']['wrong_count']['passed'] and not r['cases']['wrong_generator']['passed']
assert 'stats_record_metadata_files_bound' in r['cases']['metadata_reencoded']['failures']
assert not r['cases']['missing_session_file_rebound']['passed'] and r['cases']['missing_session_file_rebound']['checks']['stats_record_metadata_files_bound']
x=r['cases']['identical_values_relabelled_train'];assert x['passed'] and 'history_self_declared' in x['metrics']['stats_provenance']
assert 'does NOT establish' in x['metrics']['stats_provenance_note'] and 'self_declared' in x['metrics']['stats_record_generation_history']
assert not honest['passed'] and r['cli']['identical_values_relabelled_train']['exit_code']==0
# Confirm the single remaining duplicate-path endpoint, with reversed order as a control.
assert r['cases']['duplicate_wrong_first']['passed'] and r['cli']['duplicate_wrong_first']['exit_code']==0
assert not r['cases']['duplicate_wrong_last']['passed'] and r['cli']['duplicate_wrong_last']['exit_code']==1
(W/'software_round021_independent_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'passed':{k:v['passed'] for k,v in r['cases'].items()},'CLI':{k:v['exit_code'] for k,v in r['cli'].items()},
 'old_inventory_closed':True,'count_closed':True,'history_label':x['metrics']['stats_provenance']},indent=2))
