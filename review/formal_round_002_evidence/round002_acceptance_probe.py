from __future__ import annotations
from pathlib import Path
import contextlib,copy,importlib.util,io,json,sys,types
WORK=Path(__file__).resolve().parent
SNAP=WORK/"round002_snapshot"
sys.path.insert(0,str(SNAP/"src"))
spec=importlib.util.spec_from_file_location("frozen_round002_m0",SNAP/"scripts/m0_offline_smolvla_check.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
run=SNAP/"outputs/m0/smolvla_runs/20261128T223954_0140fd9d"
primary=json.loads((run/"primary_report.json").read_text(encoding="utf-8"))
replay=json.loads((run/"replay_report.json").read_text(encoding="utf-8"))
sys.modules["torch"]=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:False))
def run_case(name,mutate):
    dest=WORK/"round002_acceptance_fixtures"/name
    mod.OUT=dest;mod.RUNS=dest/"runs"
    def injected(report,device,run_dir):
        rid=report["run_id"];rr=copy.deepcopy(replay);pp=copy.deepcopy(primary)
        pp.update(run_id=rid,run_dir=str(run_dir));rr.update(run_id=rid,run_dir=str(run_dir))
        mutate(pp,rr)
        report.update(pp)
        (run_dir/"replay_report.json").write_text(json.dumps(rr),encoding="utf-8")
    mod.run_primary=injected
    sys.argv=[str(SNAP/"scripts/m0_offline_smolvla_check.py"),"--device","cpu"]
    output=io.StringIO()
    try:
        with contextlib.redirect_stdout(output):code=mod.main()
        latest=json.loads((dest/"offline_smolvla_latest.json").read_text(encoding="utf-8"))
        return {"exit_code":code,"ok":latest["ok"],"failures":latest["failures"]}
    except Exception as e:return {"uncaught_exception":type(e).__name__,"message":str(e)}
def noop(p,r):pass
def null_keys(p,r):p["weights"].update(missing_keys=None,unexpected_keys=None)
def bad_key(p,r):p["weights"]["missing_keys"]=["fixture.missing"]
def negative_diff(p,r):
    p["inference"]["repeat_same_noise_max_abs_diff"]=-1.0
    r["replay"]["chunk_max_abs_diff_vs_primary"]=-5.0
    r["target12_reload"]["normalized_state_max_abs_diff"]=-7.0
def missing_model_hash(p,r):p["download"].pop("model_safetensors_sha256",None)
def mismatching_model_hash(p,r):
    p["download"]["model_safetensors_sha256"]="0"*64
    r["model_safetensors_sha256"]="f"*64
def child_failed(p,r):p["replay_subprocess"]["exit_code"]=9
def stale(p,r):r["run_id"]="stale_run_id"
def nan_diff(p,r):r["replay"]["actions_max_abs_diff_vs_primary"]=float("nan")
result={"scope":"Real frozen main() and acceptance functions; run_primary replaced with injected report fixtures, torch import stubbed; no model/hardware/download; these are not real inference failures.","cases":{}}
for name,fn in [("positive_control",noop),("null_weight_key_lists",null_keys),("negative_absolute_differences",negative_diff),("missing_model_hash",missing_model_hash),("mismatching_model_hash",mismatching_model_hash),("real_missing_key",bad_key),("child_failed",child_failed),("stale_run_id",stale),("nonfinite_replay_difference",nan_diff)]:
    result["cases"][name]=run_case(name,fn)
(WORK/"round002_acceptance_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,indent=2))

