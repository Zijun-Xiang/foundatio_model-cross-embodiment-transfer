"""Record the completed Round 9 scene and visually inspected v0.5 documents."""
from pathlib import Path
from datetime import datetime
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
scene = json.loads((ROOT/'simulation/scene_manifest.json').read_text(encoding='utf-8'))
validation = json.loads((ROOT/'simulation/renders/validation.json').read_text(encoding='utf-8'))
snapshot = scene['cad_snapshot']
assert snapshot['source_round'] == 9
scene_hash = hashlib.sha256((ROOT/'simulation/scene.xml').read_bytes()).hexdigest()
assert validation['scene_sha256'] == scene_hash and validation['finite']
for relative, expected in snapshot['files_sha256'].items():
    assert hashlib.sha256((ROOT/snapshot['path']/relative).read_bytes()).hexdigest() == expected

qa = ROOT/'.artifacts/qa_v05_symmetric_candidate'
comparison = json.loads((qa/'comparison_v04.json').read_text(encoding='utf-8'))
docs = ['01_Claude实施指导.docx','02_交流与审查记录.docx']
qa_record = {
    'version': 'v0.5',
    'renderer': 'Microsoft Word COM PDF export, bundled Poppler page PNGs',
    'renderer_reason': 'Packaged render_docx.py previously failed because LibreOffice soffice.exe is absent; native Word fallback retained',
    'pages': {'guide': 12, 'review': 13},
    'visually_inspected_changed_pages': {'guide': [1,6,7], 'review': [1,12,13]},
    'unchanged_body_check': 'All other page bodies pixel-identical to visually inspected v0.4; only footer version changes',
    'comparison': 'comparison_v04.json',
    'remaining_visual_issues': [],
    'files_sha256': {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in docs},
}
for kind, count in qa_record['pages'].items():
    assert len(list((qa/kind).glob('page-*.png'))) == count
(qa/'qa_summary.json').write_text(json.dumps(qa_record,indent=2,ensure_ascii=False),encoding='utf-8')

path = ROOT/'review/codex_progress.json'
progress = json.loads(path.read_text(encoding='utf-8-sig'))
progress['updated_local'] = datetime.now().astimezone().isoformat()
progress['simulation'].update({
    'cad_snapshot':snapshot['path'], 'current_scene_sha256':scene_hash,
    'cad_round':9, 'cad_commit':snapshot['source_commit'],
    'candidate_status':'Symmetric Round 9 candidate imported; independent mechanical review in progress; physical fit/load unverified',
    'frozen_dependencies_verified':len(snapshot['files_sha256']),
    'nominal_view_check':'simulation/renders/nominal_view_check.json',
})
progress['documents'].update({
    'version':'v0.5', 'guide_pages':12, 'review_pages':13,
    'visual_qa':'.artifacts/qa_v05_symmetric_candidate/qa_summary.json',
    'next_update':'Independent Round 9 mechanical review after publication; current documents include Round 8 formal results and Round 9 candidate scene',
})
progress['claude'].update({
    'cad_handoff_pending':False, 'cad_handoff':snapshot['source_commit'],
    'latest_handoff_plan':'Round 9 symmetric CAD delivered; Round 10 FR8 software fixes queued',
    'latest_files_observed':'Complete Round 9 manufacturing handoff; 54 dependencies frozen and verified for scene import',
    'compact_stand_candidate':'Centered T-head and column; 24 printed instances, 18 types, maximum piece 190 mm',
})
progress['supervision']['round9_independent_review']='In progress on frozen implementation 959d48a2; no print/install release inferred'
path.write_text(json.dumps(progress,indent=2,ensure_ascii=False),encoding='utf-8')

(ROOT/'simulation/VIEWING.txt').write_text('''当前说明 2026-11-29

当前 scene.xml 是第9轮左右对称 ZED Mini 支架候选，已按完整交接冻结导入。相机、分段立柱和桌夹居中，顶部左右等长；USB及线夹按设备结构保留局部偏置。独立机械审查中，尚未验证实物适配、材料强度、蠕变或振动保持。

场景只包含两个从臂，不包括主臂。两从臂沿用原厂底板和示意夹具，摆在既有桌面前缘。大打印平台和机器人打印底座已取消。
源装配27实例，导入26实例，参考桌面由解析桌体替代。BOM为24个打印件、18类零件，最长190mm。参考实体及负对照STL不是打印清单；软垫必须按BOM采用自由态制造文件。

冻结目录 simulation/cad_snapshot/22483a644c088adf
来源实现 959d48a2ca5b437aef46ac05bbd5cb6fc5f75c4a
场景来源、54项依赖哈希和限制见 simulation/scene_manifest.json。
制造文件 cad/camera_stand/out/，按bom.json选择零件和数量；审核结论以匹配实现的正式报告为准。

查看 simulation/renders/overview.png、support_front.png、support_side.png、clamp_close.png 和 workcell_orbit.mp4。
打开交互窗口：运行 simulation/open_scene.ps1。旧窗口不会自动刷新。1回到整体视图，2看ZED左眼，3/4看左右腕部；鼠标可旋转缩放。

布局采用900×600×25mm的名义桌面，底座中心[150,75]/[750,75]mm及600mm间距待测。固定控制箱朝操作者，第一关节±55度仅供摆放。官方168×120×5mm底板未缩放；用户实物外形约170–180×120mm。
相机当前向下75°，假定光学中心约距桌面540mm；不是实测外参。ZED双目渲染的垂直FOV为60°，960×600检查图对应水平约85.46°。三个任务方块在两眼均可见，移除CAD前后方块可见像素相同；支架仍出现在画面下沿。只验证此静态布局，未验证全工作区、运动范围或真实镜头覆盖。
腕部使用官方URDF的camera_link网格黑色显示，并非照片中板载相机及金属支架的精确复原。用户报告0.5MP，官方外观参考配置0.3MP；实际视频模式和光学标定待核对。保留已有实物腕部支架。

五个手臂铰链使用假定伺服增益，夹爪固定；机器人和CAD网格仅显示，只有桌体及物块参与基础接触。500步有限数值推进不证明抓取、承重、机器人真实动力学或迁移训练完成。没有串口、相机、力矩或策略接入。

在仓库根目录运行：
.venv-sim\\Scripts\\python.exe simulation\\build_scene.py
.venv-sim\\Scripts\\python.exe simulation\\preview.py --video
.venv-sim\\Scripts\\python.exe simulation\\check_nominal_views.py
仅在新完整CAD交接后冻结：.venv-sim\\Scripts\\python.exe simulation\\cad_assembly.py --source-root <完整交接目录>

历史场景：simulation/history/round005_before_compact 与 simulation/history/round007_before_symmetric；不作为当前设计。
''',encoding='utf-8')
print(json.dumps(qa_record,ensure_ascii=True,indent=2))
