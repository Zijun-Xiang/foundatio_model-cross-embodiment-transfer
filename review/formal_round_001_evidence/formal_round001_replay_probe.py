from __future__ import annotations
import ast
import contextlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
WORK=Path(__file__).resolve().parent
SOURCE=WORK/'formal_round001_snapshot/scripts/m0_offline_smolvla_check.py'
tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_replay')
ns={'RELOAD_DIR':ROOT/'outputs/m0/reload_test','BATCH_FILE':ROOT/'outputs/m0/offline_batch.pt','OUT':ROOT/'outputs/m0','__file__':str(SOURCE)}
exec(compile(ast.Module(body=ast.parse('from __future__ import annotations').body+[fn],type_ignores=[]),str(SOURCE),'exec'),ns)
report={'scope':'fresh reviewer process, local saved six-dimensional policy replay, network disabled, no hardware','pid':os.getpid()}
start=time.perf_counter()
ns['run_replay'](report,'cuda')
report['seconds']=time.perf_counter()-start
rep=report['replay']
assert rep['shape']==[1,50,6]
assert all(math.isfinite(rep[k]) and rep[k]<=1e-5 for k in ['chunk_max_abs_diff_vs_primary','actions_max_abs_diff_vs_primary'])
report['reviewer_threshold_passed']=True
(WORK/'formal_round001_replay_results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
