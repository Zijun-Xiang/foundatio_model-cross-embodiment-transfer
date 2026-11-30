import datetime, json, os, pathlib, subprocess, time
W=pathlib.Path(__file__).resolve().parent
R=pathlib.Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
S=W/'software_round024_snapshot'
env=os.environ.copy();env.update(PYTHONPATH=str(S/'src'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
argv=[str(R/'.venv/Scripts/python.exe'),'-m','pytest','tests','-q','-p','no:cacheprovider']
t=time.perf_counter()
with (W/'software_round024_pytest_verified.log').open('w',encoding='utf-8') as out:
 p=subprocess.run(argv,cwd=S,env=env,stdout=out,stderr=subprocess.STDOUT)
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'argv':argv,'cwd':str(S),'exit_code':p.returncode,'elapsed_s':time.perf_counter()-t,'reason_for_second_run':'Initial completed log retained; initial tool output lost at context compaction, so exit status not recoverable. This run persists exit status directly.'}
(W/'software_round024_test_run.json').write_text(json.dumps(rep,indent=2),encoding='utf-8')
print(json.dumps(rep))
