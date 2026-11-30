"""FR21-01 closure: replay exact previous fixtures read-only, plus three small duplicate/distinct-path controls."""
import copy,hashlib,json,pathlib,shutil,subprocess,sys
import pyarrow as pa
import pyarrow.parquet as pq
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round022_snapshot';P=W/'software_round021_record_cases';D=W/'software_round022_record_cases'
assert not D.exists();D.mkdir();sys.path.insert(0,str(S/'src'))
from nexarm_transfer.stats_record import RECORD_REL_PATH,write_stats_record
from nexarm_transfer.dataset_check import check_dataset
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clone(name):p=D/name;shutil.copytree(P/'baseline',p);return p
old_names=['baseline','duplicate_wrong_first','duplicate_wrong_last','wrong_inventory','count_missing','missing_record','identical_values_relabelled_train']
old_hashes={str(p.relative_to(P)):sha(p) for n in old_names for p in (P/n).rglob('*') if p.is_file()}
p=clone('duplicate_good_good');rec=load(p/RECORD_REL_PATH);rec['data_files'].append(copy.deepcopy(rec['data_files'][0]));save(p/RECORD_REL_PATH,rec)
p=clone('metadata_duplicate');rec=load(p/RECORD_REL_PATH);rec['metadata_files'].append(copy.deepcopy(rec['metadata_files'][0]));save(p/RECORD_REL_PATH,rec)
p=clone('two_distinct_files');f=p/'data/chunk-000/file-000.parquet';t=pq.read_table(f)
pq.write_table(t.slice(0,20),f);pq.write_table(t.slice(20,20),p/'data/chunk-000/file-001.parquet')
ep=p/'meta/episodes/chunk-000/file-000.parquet';meta=pq.read_table(ep).to_pydict();meta['data/file_index']=[0,0,1,1];pq.write_table(pa.table(meta),ep)
write_stats_record(p,[0,1,2],'train','independent_two_file_rebind',None,{'synthetic':True})
paths={n:P/n for n in old_names};paths.update({p.name:p for p in D.iterdir() if p.is_dir()})
r={'scope':__doc__,'cases':{},'CLI':{},'original_round21_fixtures_hashes':old_hashes}
for name,path in paths.items():r['cases'][name]=check_dataset(path).as_dict()
for name in ['baseline','duplicate_wrong_first','duplicate_wrong_last','duplicate_good_good','two_distinct_files']:
    p=subprocess.run([sys.executable,str(S/'scripts/m3_dataset_check.py'),'--root',str(paths[name]),'--fps','20'],capture_output=True,text=True,encoding='utf-8',timeout=30)
    r['CLI'][name]={'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
for n in ['duplicate_wrong_first','duplicate_wrong_last','duplicate_good_good']:
    x=r['cases'][n];assert not x['passed'] and 'stats_record_data_files_bound' in x['failures']
    assert x['metrics']['stats_record_duplicate_paths']==['data/chunk-000/file-000.parquet']
    assert not x['checks']['stats_record_inventory_bound'] and r['CLI'][n]['exit_code']==1
for n in ['baseline','two_distinct_files','missing_record','identical_values_relabelled_train']:assert r['cases'][n]['passed']
assert r['CLI']['baseline']['exit_code']==r['CLI']['two_distinct_files']['exit_code']==0
assert not r['cases']['metadata_duplicate']['passed']
assert 'stats_record_inventory_bound' in r['cases']['wrong_inventory']['failures']
assert 'stats_record_count_present_and_matches' in r['cases']['count_missing']['failures']
assert 'history_self_declared' in r['cases']['identical_values_relabelled_train']['metrics']['stats_provenance']
assert all(sha(P/p)==v for p,v in old_hashes.items())
r['original_fixtures_unchanged']=True;r['assertions_passed']=True
(W/'software_round022_independent_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'passed':{k:v['passed'] for k,v in r['cases'].items()},'CLI':{k:v['exit_code'] for k,v in r['CLI'].items()},'old_fixture_hashes_unchanged':True},indent=2))
