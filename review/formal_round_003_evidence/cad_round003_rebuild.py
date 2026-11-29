"""Execute the inspected frozen generator only inside a fresh reviewer directory."""
import importlib.util, pathlib, shutil

WORK=pathlib.Path(__file__).resolve().parent
SNAP=WORK/'cad_round003_snapshot'
DEST=(WORK/'cad_round003_rebuilt').resolve()
assert DEST.is_relative_to(WORK.resolve()) and not DEST.exists()
DEST.mkdir()
for rel in ['cad/build_cad.py','cad/detail_parameters.json','cad/design_parameters.json','references/robot_model_research/official_imitation_learning/cad_reference/NexArm Baseplate.stp']:
    target=DEST/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(SNAP/rel,target)
spec=importlib.util.spec_from_file_location('frozen_cad',DEST/'cad/build_cad.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
assert m.OUT.resolve().is_relative_to(DEST)
for sub in ['stl','step','drawings']:
    assert (m.OUT/sub).resolve().is_relative_to(DEST)
raise SystemExit(m.main())
