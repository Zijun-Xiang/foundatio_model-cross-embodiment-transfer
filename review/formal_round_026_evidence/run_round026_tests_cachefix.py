import datetime,json,os,pathlib,subprocess,time
W=pathlib.Path(__file__).resolve().parent;R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer');S=W/'software_round026_snapshot'
env=os.environ.copy();env.update(PYTHONPATH=str(S/'src')+os.pathsep+str(S/'vendor/lerobot-nexarm/src'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_CACHE='../c26r')
assert (S/env['HF_DATASETS_CACHE']).resolve()==(W/'c26r').resolve()
argv=[str(R/'.venv/Scripts/python.exe'),'-m','pytest','tests','-q','-p','no:cacheprovider'];t=time.perf_counter()
with (W/'software_round026_pytest_cachefix.log').open('w',encoding='utf-8') as out:
 p=subprocess.run(argv,cwd=S,env=env,stdout=out,stderr=subprocess.STDOUT)
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'argv':argv,'cwd':str(S),'exit_code':p.returncode,'elapsed_s':time.perf_counter()-t,'HF_DATASETS_CACHE':'../c26r','resolved_cache':str((W/'c26r').resolve()),'offline_flags':['HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE'],'reason_for_rerun':'First reader tests hit Windows WinError206 due reviewer cache lock path length. Only own cache path shortened; no source/vendor change, downloads or installs.'}
(W/'software_round026_test_run_cachefix.json').write_text(json.dumps(rep,indent=2),encoding='utf-8');print(json.dumps(rep))
