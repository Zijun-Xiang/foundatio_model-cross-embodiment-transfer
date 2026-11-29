"""Bind the formal Round 9 review to unchanged scene artifacts and v0.6 docs."""
from pathlib import Path
from datetime import datetime
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
report_path = ROOT/'review/supervisor_formal_round_009.json'
report_hash = hashlib.sha256(report_path.read_bytes()).hexdigest()
assert report_hash == '4ece3850f28909c5c7f92ee83560f1e267976afbce2c1806c2f016d7df6d61f1'
report = json.loads(report_path.read_text(encoding='utf-8'))
scene_path = ROOT/'simulation/scene_manifest.json'
scene = json.loads(scene_path.read_text(encoding='utf-8'))
snapshot = scene['cad_snapshot']
assert report['baseline']['assembly_manifest_sha256'] == snapshot['files_sha256']['cad/camera_stand/out/assembly_manifest.json']
assert report['baseline']['implementation_commit'] == snapshot['source_commit']
scene_hash = hashlib.sha256((ROOT/'simulation/scene.xml').read_bytes()).hexdigest()
assert scene_hash == json.loads((ROOT/'simulation/renders/validation.json').read_text(encoding='utf-8'))['scene_sha256']
scene['candidate_status'] = 'Round 9 accepted for limited offline geometry with nonblocking FR9-01; slicing, print fit, load and dynamic clearance remain unverified'
scene['matching_cad_reviews'] = [{
    'path':report_path.relative_to(ROOT).as_posix(), 'sha256':report_hash,
    'verdict':report['verdict'], 'finding_ids':[f['id'] for f in report['findings']],
}]
scene_path.write_text(json.dumps(scene,indent=2,ensure_ascii=False),encoding='utf-8')

qa = ROOT/'.artifacts/qa_v06_round9_formal'
comparisons = json.loads((qa/'comparison_v05.json').read_text(encoding='utf-8'))
expected_changed = {'guide':{'page-01.png','page-07.png'},'review':{'page-01.png','page-13.png'}}
for kind, rows in comparisons.items():
    assert {r['page'] for r in rows if r['body_difference_bbox']} == expected_changed[kind]
qa_record = {
    'version':'v0.6', 'renderer':'Microsoft Word COM PDF export and bundled Poppler',
    'renderer_reason':'LibreOffice unavailable; retained visually verified Word fallback',
    'pages':{'guide':12,'review':13},
    'visually_inspected_changed_pages':{'guide':[1,7],'review':[1,13]},
    'unchanged_body_check':'Other page bodies pixel-identical to inspected v0.5; only footer version differs',
    'comparison':'comparison_v05.json', 'remaining_visual_issues':[],
    'files_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['01_Claude实施指导.docx','02_交流与审查记录.docx']},
}
for kind, count in qa_record['pages'].items():
    assert len(list((qa/kind).glob('page-*.png'))) == count
(qa/'qa_summary.json').write_text(json.dumps(qa_record,indent=2,ensure_ascii=False),encoding='utf-8')

path = ROOT/'review/codex_progress.json'
progress = json.loads(path.read_text(encoding='utf-8-sig'))
progress['updated_local'] = datetime.now().astimezone().isoformat()
progress['simulation']['candidate_status'] = scene['candidate_status']
progress['documents'].update(version='v0.6', visual_qa='.artifacts/qa_v06_round9_formal/qa_summary.json', next_update='Next complete software handoff and physical measurement evidence; Round 9 formal review synchronized')
progress['supervision'].update(round9_independent_review='Complete: accepted for limited offline geometry; FR7-01/02/03 closed in that scope; nonblocking FR9-01 checker finding; no physical release', round9_report=report_path.relative_to(ROOT).as_posix(),round9_report_sha256=report_hash)
path.write_text(json.dumps(progress,indent=2,ensure_ascii=False),encoding='utf-8')
view_path = ROOT/'simulation/VIEWING.txt'
view = view_path.read_text(encoding='utf-8')
view = view.replace('独立机械审查中，尚未验证实物适配、材料强度、蠕变或振动保持。','第9轮正式报告已接受有限离线几何结果，FR7-01/02/03在该范围内关闭；非阻挡项FR9-01为检查器漏检角度块，实际零件已独立确认对称。报告见review/supervisor_formal_round_009.json。尚未切片或验证实物适配、材料强度、蠕变、振动保持和动态避碰。')
view_path.write_text(view,encoding='utf-8')
print(json.dumps({'scene_xml_unchanged_sha256':scene_hash,'formal_review_sha256':report_hash,'document_qa':qa_record},indent=2,ensure_ascii=True))
