"""Exercise the actual submitted mount checker with the actual frozen old cradle."""
import importlib.util,json,pathlib,sys
import cadquery as cq
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round017_snapshot';P=W/'cad_round014_snapshot'
spec=importlib.util.spec_from_file_location('review_round17_builder',S/'cad/build_cad.py');B=importlib.util.module_from_spec(spec);sys.modules[spec.name]=B;spec.loader.exec_module(B)
cr=B.build_cradle();ab=B.build_angle_block(45);B.build_pins()
_,good=B.camera_mount_scene(45,cr,ab,origin=(450,670,519),include_crossbar=False)
saved=B.PARTS['zed_cradle'];old=cq.importers.importStep(str(P/'cad/camera_stand/out/step/zed_cradle.step'));B.PARTS['zed_cradle']=(old,saved[1])
_,bad=B.camera_mount_scene(45,cr,ab,origin=(450,670,519),include_crossbar=False)
B.PARTS['zed_cradle']=saved
r={'scope':__doc__,'new_scene_pass':good['scene_pass'],'old_scene_pass':bad['scene_pass'],'new_pad_sweep':good['sweeps']['top_pad_slides_with_bar_from_+X'],'old_pad_sweep':bad['sweeps']['top_pad_slides_with_bar_from_+X'],'old_static_pairwise_pass':bad['pairwise']['pass'],'author_negative_control':good['pad_channel_negative_control']}
assert r['new_scene_pass'] is True and r['old_scene_pass'] is False and r['old_static_pairwise_pass'] is True
(W/'cad_round017_checker_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(r,indent=2))
