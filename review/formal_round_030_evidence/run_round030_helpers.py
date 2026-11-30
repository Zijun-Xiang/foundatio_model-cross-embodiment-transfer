import datetime,json,os,pathlib,subprocess,time
W=pathlib.Path(__file__).resolve().parent;R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer');S=W/'software_round030_snapshot'
env=os.environ.copy();env.update(PYTHONPATH=str(S/'src')+os.pathsep+str(S/'vendor/lerobot-nexarm/src'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_CACHE='work/c30r',NEXARM_SKIP_MODEL_TESTS='1',CUDA_VISIBLE_DEVICES='')
argv=[str(R/'.venv/Scripts/python.exe'),'-m','pytest',str(S/'tests/test_train_step_helpers.py'),'-c',str(S/'pyproject.toml'),'-o','addopts=','-q','-p','no:cacheprovider'];t=time.perf_counter()
with (W/'software_round030_pytest.log').open('w',encoding='utf-8') as out:p=subprocess.run(argv,cwd=W.parent,env=env,stdout=out,stderr=subprocess.STDOUT)
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'argv':argv,'cwd':str(W.parent),'exit_code':p.returncode,'elapsed_s':time.perf_counter()-t,'scope':'Only new helper tests; GPU placeholder explicitly skipped. No previous test matrix.'}
(W/'software_round030_test_run.json').write_text(json.dumps(rep,indent=2),encoding='utf-8');print(json.dumps(rep))
