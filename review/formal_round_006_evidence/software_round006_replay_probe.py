"""Fresh-process replay control and stats-binding fault. Writes only reviewer files."""
import copy,hashlib,json,os,pathlib,shutil,subprocess,sys,time

W=pathlib.Path(__file__).resolve().parent
R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
S=W/'software_round006_snapshot'
RUN='20261129T002340_34ded8ef'
REL=pathlib.Path('outputs/m0/smolvla_runs')/RUN
B=W/'software_round006_replay_bundle'
assert not B.exists()
B.mkdir()
manifest=json.loads((S/REL/'artifact_manifest.json').read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
for rel,want in manifest['files'].items():
    source=S/REL/rel
    if not source.exists():source=R/REL/rel
    assert sha(source)==want,(rel,'baseline changed')
    dest=B/rel;dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,dest)
    assert sha(dest)==want,rel
for name in ['artifact_manifest.json','primary_report.json']:
    shutil.copy2(S/REL/name,B/name)

env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONUTF8='1')
script=S/'scripts/m0_offline_smolvla_check.py'
cmd=[sys.executable,str(script),'--replay','--device','cuda','--run-dir',str(B),'--run-id',RUN]
result={'offline_environment':{k:env[k] for k in ['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE','HF_HUB_DISABLE_TELEMETRY']},'baseline_run_id':RUN,'model_sha256':manifest['files']['reload_test/model.safetensors'],'replay_command':cmd}
def replay(label):
    t0=time.perf_counter()
    p=subprocess.run(cmd,cwd=W,capture_output=True,text=True,encoding='utf-8',errors='replace',env=env,timeout=180)
    (W/f'software_round006_replay_{label}.log').write_text(p.stdout+'\nSTDERR\n'+p.stderr,encoding='utf-8')
    rep=json.loads((B/'replay_report.json').read_text(encoding='utf-8'))
    shutil.copy2(B/'replay_report.json',W/f'software_round006_replay_{label}.json')
    data={'exit_code':p.returncode,'seconds':time.perf_counter()-t0,'ok':rep['ok'],'acceptance':rep.get('acceptance'),'replay':rep.get('replay'),'target12_reload':rep.get('target12_reload'),'hash_mismatches_from_parent':{k:{'expected':v,'actual':rep.get('artifact_sha256',{}).get(k)} for k,v in manifest['files'].items() if rep.get('artifact_sha256',{}).get(k)!=v}}
    print(label,json.dumps(data),flush=True)
    return data
result['control']=replay('control')
assert result['control']['exit_code']==0,'Control must pass before interpreting the injected fault'

# Perturb actual action means in BOTH pre- and post-processing statistics. State
# stats and all 9 required hashes are unchanged; an inverse round-trip alone will
# still recover the input while the action normalization semantics have changed.
from safetensors.torch import load_file,save_file
changes=[]
for rel in ['target12/policy_preprocessor_step_5_normalizer_processor.safetensors','target12/policy_postprocessor_step_0_unnormalizer_processor.safetensors']:
    p=B/rel;state=load_file(str(p));keys=[k for k in state if k.endswith('action.mean')]
    assert len(keys)==1,list(state)
    k=keys[0];old=state[k].clone();state[k]=old+100.0
    save_file(state,str(p))
    changes.append({'file':rel,'key':k,'shape':list(old.shape),'added_to_each_mean':100.0,'old_values':old.tolist(),'new_values':state[k].tolist(),'before_sha256':manifest['files'][rel],'after_sha256':sha(p)})
result['injected_changes']=changes
result['perturbed_stats']=replay('perturbed_stats')
eval_cmd=[sys.executable,str(script),'--evaluate-only',str(B/'primary_report.json'),str(B/'replay_report.json')]
p=subprocess.run(eval_cmd,cwd=W,capture_output=True,text=True,encoding='utf-8',env=env,timeout=30)
result['primary_evaluate_only_after_stats_mutation']={'command':eval_cmd,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
result['original_model_unchanged']=sha(R/REL/'reload_test/model.safetensors')==manifest['files']['reload_test/model.safetensors']
result['original_statistics_unchanged']={row['file']:sha(R/REL/row['file'])==row['before_sha256'] for row in changes}
(W/'software_round006_replay_probe_results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
print('DONE',json.dumps({'control_exit':result['control']['exit_code'],'perturbed_exit':result['perturbed_stats']['exit_code'],'primary_acceptance_exit':p.returncode,'original_model_unchanged':result['original_model_unchanged'],'original_statistics_unchanged':result['original_statistics_unchanged']}),flush=True)

