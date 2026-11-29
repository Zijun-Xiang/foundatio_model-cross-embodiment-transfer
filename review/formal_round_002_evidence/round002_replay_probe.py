from __future__ import annotations
from pathlib import Path
import ast,hashlib,json,math,os,sys,time
WORK=Path(__file__).resolve().parent
SNAP=WORK/"round002_snapshot"
ROOT=Path(r"C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer")
sys.path.insert(0,str(SNAP/"src"))
from nexarm_transfer.offline_acceptance import AcceptanceCriteria,evaluate_replay
source=SNAP/"scripts/m0_offline_smolvla_check.py"
tree=ast.parse(source.read_text(encoding="utf-8"))
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ["sha256_file","run_replay"]]
ns={"Path":Path,"hashlib":hashlib,"os":os}
exec(compile(ast.Module(body=ast.parse("from __future__ import annotations").body+nodes,type_ignores=[]),str(source),"exec"),ns)
rid="20261128T223954_0140fd9d"
run=ROOT/"outputs/m0/smolvla_runs"/rid
primary=json.loads((SNAP/"outputs/m0/smolvla_runs"/rid/"primary_report.json").read_text(encoding="utf-8"))
r={"run_id":rid,"revision":primary["revision"],"hardware_connected":False,"reviewer_pid":os.getpid(),"scope":"fresh reviewer process, frozen round-2 replay function, existing local artifacts, offline only"}
t=time.perf_counter()
ns["run_replay"](r,"cuda",run)
r["ok"]=True
accepted=evaluate_replay(r,rid,primary["input_sha256"],AcceptanceCriteria(primary["revision"]))
r["reviewer_acceptance"]=accepted.as_dict();r["elapsed_s"]=time.perf_counter()-t
assert accepted.passed,accepted.failures
assert all(math.isfinite(v) and v<=1e-5 for v in [r["replay"]["chunk_max_abs_diff_vs_primary"],r["replay"]["actions_max_abs_diff_vs_primary"],r["target12_reload"]["normalized_state_max_abs_diff"],r["target12_reload"]["roundtrip_max_abs_diff"]])
(WORK/"round002_replay_results.json").write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
print(json.dumps(r,indent=2))

