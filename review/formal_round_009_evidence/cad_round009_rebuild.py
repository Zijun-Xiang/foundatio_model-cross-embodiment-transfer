"""Run inspected frozen camera-only generator in a fresh reviewer directory."""
import importlib.util,pathlib,shutil
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round009_snapshot';DEST=(W/'cad_round009_rebuilt').resolve()
assert DEST.is_relative_to(W.resolve()) and not DEST.exists();DEST.mkdir()
for rel in ['cad/build_cad.py','cad/detail_parameters.json','cad/design_parameters.json','cad/camera_stand/build_camera_stand.py','cad/camera_stand/stand_parameters.json']:
    p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/rel,p)
spec=importlib.util.spec_from_file_location('frozen_cad9',DEST/'cad/camera_stand/build_camera_stand.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.OUT.resolve().is_relative_to(DEST) and m.B.OUT.resolve().is_relative_to(DEST)
for sub in ['stl','step','drawings']:assert (m.OUT/sub).resolve().is_relative_to(DEST)
raise SystemExit(m.main())
