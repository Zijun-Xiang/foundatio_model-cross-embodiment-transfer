"""Fault injection in a reviewer copy only; author source remains byte-identical."""
import importlib.util,json,pathlib,shutil
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round005_snapshot';DEST=(W/'cad_round005_fault_build').resolve()
assert DEST.is_relative_to(W.resolve()) and not DEST.exists();DEST.mkdir()
for rel in ['cad/build_cad.py','cad/detail_parameters.json','cad/design_parameters.json','references/robot_model_research/official_imitation_learning/cad_reference/NexArm Baseplate.stp']:
    p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/rel,p)
spec=importlib.util.spec_from_file_location('cad5_faults',DEST/'cad/build_cad.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.OUT.resolve().is_relative_to(DEST)
class Broken:
    def val(self):raise RuntimeError('reviewer injected Boolean input failure')
sc=m.Scene('reviewer_failure');sc.solids={'a':m.box(10,10,10),'bad':Broken()}
pair=sc.pairwise_interference();sweep=sc.sweep_check('reviewer_bad',m.box(10,10,10),set())
assert not pair['pass'] and pair['errors'] and not sweep['pass'] and sweep['errors']
# Keep the unexpected CHECK_ERRORS so a full generator run must fail even if all
# nominal geometry tests pass. Also perturb one recorded CAD volume after export.
original=m.export_parts
def injected_export():
    data=original();data['soft_pad_floor']['cad_volume_mm3']*=10;return data
m.export_parts=injected_export
code=m.main()
mesh=json.loads((m.OUT/'mesh_report.json').read_text(encoding='utf-8'))
row=mesh['parts']['soft_pad_floor']
report={'pairwise_bad_shape':pair,'sweep_bad_shape':sweep,'full_main_return_code':code,'full_main_check_errors':mesh['summary']['check_errors'],'mesh_volume_negative':row,'all_negative_controls_rejected':bool(code==1 and not row['volume_matches_cad_within_1pct'] and not row['ok'] and mesh['summary']['check_errors'])}
(W/'cad_round005_checker_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
assert report['all_negative_controls_rejected']
raise SystemExit(code)
