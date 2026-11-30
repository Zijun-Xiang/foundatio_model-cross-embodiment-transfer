"""Separate content/identity rejection from PNG hash rejection; no production files changed."""
import hashlib,json,pathlib,shutil,subprocess,sys
import pyarrow as pa
import pyarrow.parquet as pq
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round024_snapshot';D=W/'software_round024_capture_cases_v2'
sys.path.insert(0,str(S/'src'))
from nexarm_transfer.bundle_recorder import TRACE_REL_PATH
from nexarm_transfer.dataset_check import check_dataset
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=D/'image_wrong_code_rebound';assert not p.exists();shutil.copytree(D/'baseline',p)
t=pq.read_table(p/TRACE_REL_PATH);d=t.to_pydict();c=json.loads(d['cameras_json'][0]);c2=json.loads(d['cameras_json'][1]);role='zed_left'
(p/c[role]['image_path']).write_bytes((p/c2[role]['image_path']).read_bytes())
c[role]['image_sha256']=sha(p/c[role]['image_path']);d['cameras_json'][0]=json.dumps(c)
pq.write_table(pa.table(d,schema=t.schema),p/TRACE_REL_PATH)
rp=p/'meta/nexarm_stats_record.json';r=json.loads(rp.read_text())
for ent in r['metadata_files']:
 if ent['path']==TRACE_REL_PATH:ent['sha256']=sha(p/TRACE_REL_PATH)
rp.write_text(json.dumps(r),encoding='utf-8')
report={'content_control':check_dataset(p).as_dict(),'CLI':{}}
for name,path in [('image_wrong_code_rebound',p),('legacy_without_trace',W/'software_round021_record_cases/baseline')]:
 r=subprocess.run([sys.executable,str(S/'scripts/m3_dataset_check.py'),'--root',str(path),'--fps','20'],capture_output=True,text=True,encoding='utf-8',timeout=30)
 report['CLI'][name]={'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
assert report['content_control']['failures']==['capture_trace_images_bound']
assert report['CLI']['image_wrong_code_rebound']['exit_code']==1 and report['CLI']['legacy_without_trace']['exit_code']==0
(W/'software_round024_rebound_control_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({'failures':report['content_control']['failures'],'image_problems':report['content_control']['metrics']['capture_trace_image_problems'],'CLI':{k:v['exit_code'] for k,v in report['CLI'].items()}},indent=2))
