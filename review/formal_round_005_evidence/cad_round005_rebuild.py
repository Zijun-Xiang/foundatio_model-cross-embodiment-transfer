"""Run the already inspected frozen generator in a fresh reviewer-owned directory."""
import importlib.util,pathlib,shutil
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round005_snapshot';DEST=(W/'cad_round005_rebuilt').resolve()
assert DEST.is_relative_to(W.resolve()) and not DEST.exists()
DEST.mkdir()
for rel in ['cad/build_cad.py','cad/detail_parameters.json','cad/design_parameters.json','references/robot_model_research/official_imitation_learning/cad_reference/NexArm Baseplate.stp']:
    p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/rel,p)
spec=importlib.util.spec_from_file_location('cad5_frozen_rebuild',DEST/'cad/build_cad.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.OUT.resolve().is_relative_to(DEST)
for sub in ['stl','step','drawings']:assert (m.OUT/sub).resolve().is_relative_to(DEST)
raise SystemExit(m.main())
