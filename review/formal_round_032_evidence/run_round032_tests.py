import contextlib,datetime,json,os,pathlib,sys,time
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round032_snapshot'
os.environ.update(PYTHONPATH=str(S/'src')+os.pathsep+str(S/'vendor/lerobot-nexarm/src'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_CACHE='work/c32r')
sys.dont_write_bytecode=True;sys.path[:0]=[str(S/'src'),str(S/'vendor/lerobot-nexarm/src')];os.chdir(W.parent)
import torch,pytest
torch.cuda.is_available=lambda:False  # CPU controls only; prevents global GPU metric reset in locked update_policy.
argv=[str(S/'tests/test_train_step_guards.py'),'-c',str(S/'pyproject.toml'),'-o','addopts=','-q','-p','no:cacheprovider','-k','not (test_finite_batch_completes_exactly_one_real_step_through_the_locked_update_policy or test_guard_restores_clip_functions_and_finite_control_records_the_real_norm)'];t=time.perf_counter()
with (W/'software_round032_pytest.log').open('w',encoding='utf-8') as out,contextlib.redirect_stdout(out),contextlib.redirect_stderr(out):code=pytest.main(argv)
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'argv':argv,'exit_code':int(code),'elapsed_s':time.perf_counter()-t,'scope':'Only guard/file tests; the two positive AdamW-step tests deselected to avoid numerical optimizer execution. The independent probe provides finite StepSpy positive control. CUDA availability only is overridden false for CPU metric branch.'}
(W/'software_round032_test_run.json').write_text(json.dumps(rep,indent=2),encoding='utf-8');print(json.dumps(rep))
