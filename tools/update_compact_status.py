"""Record the imported Round 7 candidate and the later symmetry requirement."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,shutil

root=Path(__file__).resolve().parents[1]
sim=root/'simulation'
record=json.loads((sim/'scene_manifest.json').read_text(encoding='utf-8'))
record['superseded_by_symmetry_request']=True
record['candidate_status']='Round 7 asymmetric candidate superseded by user symmetry request; next compact symmetric CAD pending. Clamp retention also not accepted.'
(sim/'scene_manifest.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
progress=json.loads((root/'review/codex_progress.json').read_text(encoding='utf-8'))
progress['updated_local']=datetime.now(ZoneInfo('America/New_York')).isoformat()
progress['user_update']='Compact ZED support must have a left-right symmetric shape; centred T-shaped main support is the preferred interpretation'
s=progress['simulation']
s.update(cad_snapshot=record['cad_snapshot']['path'],current_scene_sha256=hashlib.sha256((sim/'scene.xml').read_bytes()).hexdigest(),cad_round=7,cad_commit=record['cad_snapshot']['source_commit'],current_slots_mm=None,candidate_status=record['candidate_status'],frozen_dependencies_verified=len(record['cad_snapshot']['files_sha256']))
progress['claude'].update(cad_handoff=record['cad_snapshot']['source_commit'],cad_handoff_pending=True,latest_handoff_plan='Round 7 asymmetric compact stand complete; software Round 8 queued. User symmetry requirement sent in codex_013 for next mechanical candidate.',scope_handoff='codex_013 written to shared repository; symmetry acknowledgment not yet observed',compact_stand_candidate='Round 7 asymmetric layout imported as history; symmetric shape pending')
progress['documents']['next_update']='v0.4 being generated with compact-only symmetric scope and Round 6 review; render QA pending'
progress['supervision']['current_mechanical_scope']='Compact symmetric ZED stand; existing Round 7 review findings retained for reused clamp and cradle interfaces'
(root/'review/codex_progress.json').write_text(json.dumps(progress,indent=2),encoding='utf-8')
(sim/'VIEWING.txt').write_text('''当前说明 2026-11-29

用户最新要求：ZED支架的主结构左右对称、相机居中。下一方案优先居中桌夹和分段立柱配等长T形顶部，小前伸避开镜头/画面。详见review/codex_to_claude_013.md。

现有scene.xml和renders是第7轮偏置单柱方案的历史候选，尚未按新增对称要求改造。不要将它当作最终造型或可直接安装的支架。桌夹保持问题仍在独立审查中。
本场景已取消大打印平台，只显示既有桌面、两只从臂的官方几何、原厂底板、示意桌夹和紧凑相机支架。主臂不进入仿真。

第7轮候选：源28实例，导入27实例（参考桌面用解析桌面替代）；BOM为25打印件/19类，最长单件175mm。打印件数量与装配参考实例数不是同一概念。软垫制造自由态与压缩装配态分别保存。
当前相机名义光学中心约距桌面538mm，向下70度；镜头位置、FOV、桌厚25mm及900×600mm桌面均未实测。底座中心[150,75]/[750,75]mm及600mm间距是布局值。
两控制箱朝操作者，第一关节±55度仅供摆放。原厂参考底板168×120×5mm未缩放，用户实物报告约170–180×120mm。原厂夹具只作示意，不新增机器人打印底座。

腕部保留官方URDF的camera_link网格并改为黑色。它还不是照片中小相机和折弯支架的精确复原；官方外观图来源见references/robot_model_research/wrist_camera_research/source_manifest.json。用户报告0.5MP，官方参考配置标0.3MP，实际型号和视频模式待核对。
五个手臂铰链使用假定伺服增益，夹爪固定。机器人和CAD网格不参与精确碰撞；只有桌面与物块作基础接触。500步有限数值推进不证明承重、真实动力学或抓取任务训练完成。
当前没有相机、串口、力矩或策略接入，没有实机运动。

打开交互窗口：运行simulation/open_scene.ps1。已打开的旧窗口不会自动刷新，应重新打开才能看到新scene.xml。
生成：.venv-sim\\Scripts\\python.exe simulation\\build_scene.py
检查与截图：.venv-sim\\Scripts\\python.exe simulation\\preview.py
环绕视频：.venv-sim\\Scripts\\python.exe simulation\\preview.py --video
仅收到完整新CAD后冻结：.venv-sim\\Scripts\\python.exe simulation\\cad_assembly.py --source-root <完整冻结目录>
当前冻结：simulation/cad_snapshot/e755477fb4ef1e99；来源实现3bc023928ad5cf87ca2d3c839b374ba1d5d3c0bc。
原第5轮平台场景已另存simulation/history/round005_before_compact，非当前设计目标。
''',encoding='utf-8')
print('Recorded camera-only candidate and symmetry requirement; prior v0.3 rendered PDFs remain in .artifacts/qa_v03_round5_formal')
