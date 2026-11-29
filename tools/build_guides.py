"""Build the user's Word implementation guide and review record with bundled Python."""
from pathlib import Path
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / ".artifacts"
ART.mkdir(exist_ok=True)
DATE = "2026年11月28日"
SHA = "1c34c47ad49d139c7d2aa6118d80d2aebb69ecf1"
MODEL_SHA = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
TEXT = []


def shade(cell, fill):
    pr = cell._tc.get_or_add_tcPr()
    node = OxmlElement("w:shd")
    node.set(qn("w:fill"), fill)
    pr.append(node)


def font(run, size=11, bold=False):
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")


def make_doc(label):
    d = Document()
    for border in list(d.styles.element.iter(qn("w:pBdr"))):
        border.getparent().remove(border)
    sec = d.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin, sec.bottom_margin = Inches(.68), Inches(.65)
    sec.left_margin = sec.right_margin = Inches(.72)
    sec.header_distance = sec.footer_distance = Inches(.28)
    for name in ["Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "List Bullet", "List Number"]:
        s = d.styles[name]
        s.font.name = "Calibri"
        s.font.color.rgb = RGBColor(0, 0, 0)
        s.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.line_spacing = 1.12
    d.styles["Normal"].font.size = Pt(11)
    d.styles["Title"].font.size = Pt(23)
    d.styles["Title"].font.bold = True
    d.styles["Heading 1"].font.size = Pt(16)
    d.styles["Heading 1"].paragraph_format.space_before = Pt(8)
    d.styles["Heading 2"].font.size = Pt(12.5)
    d.styles["Heading 2"].paragraph_format.space_before = Pt(7)
    for name in ["Heading 1", "Heading 2"]:
        d.styles[name].paragraph_format.keep_with_next = True
    h = sec.header.paragraphs[0]
    font(h.add_run(label), 8.5)
    h.paragraph_format.space_after = Pt(0)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    font(footer.add_run("v0.1  |  " + DATE + "  |  "), 8)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    footer._p.append(fld)
    d.core_properties.title = label
    d.core_properties.author = "项目实施与审查工作组"
    d.core_properties.subject = "SmolVLA 向 Hiwonder NexArm 的迁移实施与证据审查"
    return d


def p(d, text, bold=False, size=None):
    TEXT.append(text)
    x = d.add_paragraph()
    r = x.add_run(text)
    font(r, size or 11, bold)
    x.paragraph_format.widow_control = True
    return x


def head(d, text, level=1):
    TEXT.append("\n" + text)
    return d.add_paragraph(text, style=f"Heading {level}")


def bullets(d, items):
    for s in items:
        TEXT.append("• " + s)
        x = d.add_paragraph(style="List Bullet")
        font(x.add_run(s))
        x.paragraph_format.space_after = Pt(5)


def table(d, headings, rows, widths):
    TEXT.append(" | ".join(headings))
    t = d.add_table(rows=1, cols=len(headings))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for c, w in zip(t.columns, widths):
        c.width = Inches(w)
    pr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for name in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        x = OxmlElement("w:" + name)
        for k, v in {"val": "single", "sz": "4", "color": "D9D9D9"}.items():
            x.set(qn("w:" + k), v)
        borders.append(x)
    pr.append(borders)
    for ri, vals in enumerate([headings] + rows):
        row = t.rows[0] if ri == 0 else t.add_row()
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            repeat = OxmlElement("w:tblHeader")
            trpr.append(repeat)
        for ci, (cell, text) in enumerate(zip(row.cells, vals)):
            cell.width = Inches(widths[ci])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cp = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for side, amount in [("top", 85), ("bottom", 85), ("left", 90), ("right", 90)]:
                v = OxmlElement("w:" + side)
                v.set(qn("w:w"), str(amount))
                v.set(qn("w:type"), "dxa")
                margins.append(v)
            cp.append(margins)
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.line_spacing = 1.06
            font(para.add_run(str(text)), 10.2, ri == 0)
            if ri == 0:
                shade(cell, "DCE7F1")
            elif ri % 2 == 0:
                shade(cell, "F5F7F9")
        if ri:
            TEXT.append(" | ".join(str(v) for v in vals))
    d.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def code(d, text):
    TEXT.append(text)
    for line in text.splitlines():
        q = d.add_paragraph()
        q.paragraph_format.space_after = Pt(0)
        q.paragraph_format.line_spacing = 1.0
        r = q.add_run(line)
        font(r, 9)
        r.font.name = "Consolas"
    d.add_paragraph().paragraph_format.space_after = Pt(0)


def link(d, label, url):
    TEXT.append(label + " " + url)
    para = d.add_paragraph()
    para.paragraph_format.space_after = Pt(5)
    rel = para.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("r:id"), rel)
    run = OxmlElement("w:r")
    prop = OxmlElement("w:rPr")
    col = OxmlElement("w:color")
    col.set(qn("w:val"), "1B4C78")
    prop.append(col)
    run.append(prop)
    txt = OxmlElement("w:t")
    txt.text = label
    run.append(txt)
    hl.append(run)
    para._p.append(hl)


def page(d, title):
    d.add_page_break()
    head(d, title)


def bench_diagram():
    im = Image.new("RGB", (1500, 740), "white")
    dr = ImageDraw.Draw(im)
    regular = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 24)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    bold = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 28)
    ink, blue, gray = "#1F2A35", "#315F7D", "#DCE4E9"
    dr.text((28, 20), "共用实验台布局草案", font=bold, fill=ink)
    dr.text((28, 65), "俯视图  900 × 600 mm  |  既有桌面承托  |  所有尺寸均为设计值", font=regular, fill=ink)
    x0, y0, scale = 55, 165, 1.05
    for j in range(4):
        for i in range(6):
            x, y = x0+i*150*scale, y0+j*150*scale*.72
            dr.rectangle((x,y,x+150*scale,y+150*scale*.72),outline="#AAB6C0",width=2,fill="#F6F8FA")
    for x, label in [(x0+150*scale, "左从臂"), (x0+750*scale, "右从臂")]:
        y = y0+(600-375)*scale*.72
        dr.rectangle((x-65,y-45,x+65,y+45),fill="#DCE7F1",outline=blue,width=3)
        dr.text((x-38,y-15),label,font=small,fill=ink)
    dr.rectangle((x0+320*scale,y0+300*scale*.72,x0+580*scale,y0+540*scale*.72),outline=blue,width=3)
    dr.text((x0+345*scale,y0+400*scale*.72),"操作区域",font=regular,fill=ink)
    dr.line((x0+50*scale,y0+50*scale*.72,x0+850*scale,y0+50*scale*.72),fill=ink,width=13)
    for x in [x0+50*scale,x0+850*scale]:
        dr.rectangle((x-15,y0+20,x+15,y0+60),fill=ink)
    dr.rectangle((x0+390*scale,y0+30,x0+510*scale,y0+62),fill="#879CAB",outline=ink,width=2)
    dr.text((x0+375*scale,y0-35),"ZED Mini 龙门横梁",font=small,fill=ink)
    dr.text((x0+390*scale,655),"操作人员侧",font=regular,fill=ink)
    dr.text((1060,165),"结构约定",font=bold,fill=ink)
    notes=["24 块 150 mm 平台模块","每块下方均有桌面支承","机器人座下设独立支承","双立柱及侧向三角撑","相机高度初值 650 mm","托架用滑片和插销固定","USB 线单独固定在横梁","先试装 再做动态验证"]
    for k, s in enumerate(notes):
        dr.text((1060,220+k*47),s,font=small,fill=ink)
    path = ART/"bench_concept.png"
    im.save(path)
    return path


def guide():
    global TEXT
    TEXT = []
    d = make_doc("SmolVLA 向 NexArm 迁移实施指导")
    d.add_paragraph("SmolVLA 向 NexArm\n迁移实施指导", style="Title")
    p(d, "给 Claude 的工程任务书与实验验收依据", bold=True, size=13)
    p(d, DATE + "  |  v0.1  |  文档与离线规划阶段")
    p(d, "请在用户指定工作目录中建立可复现的 SmolVLA 微调、数据采集和实机评估流程，并完成相机与两个从臂共用实验台的参数化设计。先验证单臂，再扩展双臂；以可检查的代码、数据、打印文件和真实测试证据交付。")
    p(d, "本版已核对论文、模型配置和厂家代码；尚未连接机械臂、完成训练或验证任何打印件承重。正文中的设计尺寸、数据预算和验收阈值是本项目建议，须按实测结果更新。", bold=True)
    head(d, "已知设备与任务边界", 2)
    table(d, ["项目", "当前事实", "证据状态"], [
        ["机械臂", "Hiwonder 全金属 Advanced Kit 两套；按两主两从规划", "用户提供；型号标签和固件待核对"],
        ["视觉", "ZED Mini 一台；从臂腕部相机两台", "用户提供；腕部型号待补充"],
        ["现场电脑", "Windows 11 26H2；RTX 4060 8GB", "用户提供；驱动与实测速度待核对"],
        ["训练资源", "Google Colab", "GPU 型号与配额按会话记录"],
        ["打印资源", "12 台 Bambu Lab H2D FDM 打印机", "用户提供；材料和喷嘴待确认"],
        ["实验台", "相机和两个从臂共用完整平台；桌面空间足够", "以既有坚固桌面承托的平台为设计假设"],
    ], [1.05,3.65,2.36])
    p(d, "ZED Mini 必须无螺丝固定。机器人底座固定需遵循实物接口；用户尚未要求机器人底座也取消原厂紧固件。平台不以未经验证的打印长腿独立支撑。")
    p(d, "工作目录  C:\\Users\\xiang\\Documents\\GitHub\\foundatio_model-cross-embodiment-transfer", size=9)

    page(d, "1 明确迁移问题与对照实验")
    p(d, "研究问题是：来自其他机器人示范的 SmolVLA 预训练，能否降低 NexArm 完成目标任务所需的数据量，或在相同目标数据与训练预算下提高实机成功率。两台相同 NexArm 之间的复用应另称同本体设备迁移。")
    head(d, "参考资料支持的结论", 2)
    p(d, "论文描述了视觉语言骨干与动作专家、社区机器人数据预训练、实机微调和异步推理。论文 Table 2 的仿真实验中，SmolVLA 的 VLA Pt 标为 No，不能据此声称所发布的实机 checkpoint 已经零样本迁移到仿真机器人。论文没有验证本项目 NexArm。[S1]")
    p(d, "官方教程支持使用自己的 LeRobot 数据微调；模型配置给出三路图像、6 维状态和动作，以及 32 维最大填充空间。32 是张量容量，不是对任意关节语义的自动适配。[S2][S4]")
    head(d, "预先固定实验组", 2)
    table(d, ["组别", "初始化与数据", "用于回答的问题"], [
        ["A 主实验", "加载固定版本 smolvla_base；用 NexArm 目标示范微调", "机器人预训练能否迁移"],
        ["B 核心对照", "同一 SmolVLA 架构和原始 VLM；动作专家及机器人专用投影重新初始化；只用同一批目标示范", "与没有机器人动作预训练相比是否获益"],
        ["C 工程对照", "ACT；使用相同目标数据、摄像头和测试场景", "是否优于实用模仿学习基线"],
    ], [1.0,3.8,2.26])
    p(d, "B 组必须审计参数来源：不能先完整加载 A 再仅重置最后一层，也不能把已有机器人预训练的 state/action 投影留下。保留相同 VLM 起点、冻结策略及更新预算，记录加载键和随机种子。若比较设置不同，在结论中明示。")
    head(d, "分两阶段开展", 2)
    bullets(d, [
        "单臂任务暂定为抓取物体并放入容器。先建立稳定任务，再比较嵌套的 10、25、50 条训练示范；这三个数是项目设计，不是成功保证。",
        "双臂阶段先做工作区分离的协调放置，再考虑交接或一臂固定、一臂操作。双臂任务需要相应示范，不能只拼接两个单臂动作就声称学会协作。",
        "检查预训练数据列表和 checkpoint 来源是否包含目标本体。无法完全确认时，报告预训练到 NexArm 的适配，不声称严格未见本体或零样本迁移。",
    ])

    page(d, "2 固定软件环境与执行范围")
    p(d, "Windows 电脑负责相机、串口、现场推理与控制；Colab 负责离线训练。RTX 4060 8GB 可作为本地推理候选，是否达到目标频率须测量全链路延迟。不要把模型能装入显存等同于控制实时性。")
    table(d, ["来源", "本次核查版本", "实施要求"], [
        ["NexArm 仓库", SHA, "先复现此版本；变更版本需记录差异"],
        ["SmolVLA 模型", MODEL_SHA, "权重、配置、processor 同一 revision"],
        ["论文", "arXiv 2506.01844v1", "区分论文设置与当前软件"],
        ["LeRobot 教程", "main 动态网页，核查于 2026 11 28", "按实际源码与 CLI 帮助核实参数"],
    ], [1.15,3.45,2.46])
    head(d, "先完成无硬件环境检查", 2)
    bullets(d, [
        "记录 Python、PyTorch、CUDA、NVIDIA 驱动、视频后端及依赖锁文件；当前 fork 声明 Python 至少 3.12。先使用独立环境，不混装同名官方 LeRobot 和厂家 fork。",
        "README 推荐的 nexarm extra 在核查版本 pyproject.toml 中未定义。hardware、training、smolvla 是可见的有效选项；执行安装前继续检查解析结果，不把警告当成硬件支持已安装。[S3]",
        "通过 import、配置解析、视频解码、离线样本推理和保存重载检查后，再准备硬件测试。禁止在探测电脑配置时调用 NexArmFollower.connect。",
    ])
    p(d, "以下是给 Claude 改成平台脚本的命令模板；本次仅静态核查，未在用户机器人环境执行。", size=10)
    code(d, """git clone https://github.com/Hiwonder/lerobot-nexarm.git vendor/lerobot-nexarm
git -C vendor/lerobot-nexarm checkout 1c34c47ad49d139c7d2aa6118d80d2aebb69ecf1
# 在已选择的 Python 3.12 或兼容版本虚拟环境中
python -m pip install -e "./vendor/lerobot-nexarm[hardware,training,smolvla]"
python -m pip check
lerobot-train --help""")
    head(d, "交付环境检查证据", 2)
    p(d, "输出 environment_report.json、实际安装锁文件、导入日志、CLI 帮助快照和一个可重放的离线 batch。文件中记录版本与设备能力，不记录访问令牌。数据与权重默认本地或私有保存。")
    p(d, "Colab 的 GPU 与运行时限制会变化。准备 checkpoint、优化器和调度器状态、随机数状态及恢复测试；不要承诺某个 Colab 实例必定连续完成训练。[S7]")

    page(d, "3 适配 NexArm 状态与动作")
    p(d, "商品标题中的 Compatible for SO-ARM101 不是协议证明。当前 NexArm 驱动采用自定义串口协议；先核对控制板、固件和设备角色，再确定硬件类。[S3]")
    table(d, ["检查项", "核查代码行为", "Claude 必须验证"], [
        ["动作维度", "顺序为 shoulder_pan、shoulder_lift、elbow_flex、wrist_flex、wrist_roll、gripper", "单臂 6 个值包含夹爪；不是再增加一个第 7 维"],
        ["数值语义", "读写使用 0 到 4095 的原始舵机数值", "不要当成弧度；建立每关节真实范围及单位表"],
        ["主从映射", "leader.get_action 已调用肩关节镜像及夹爪映射", "采集与执行只做一次转换"],
        ["校准", "calibrate 写入默认范围和偏置", "文件存在不能证明完成物理限位测量"],
        ["连接与断开", "connect 会配置力矩；默认断开可关闭力矩", "连接不属于纯读取；断开前考虑重力下坠"],
    ], [1.05,3.05,2.96])
    head(d, "双臂适配器的契约", 2)
    p(d, "以 left 和 right 为固定名称空间，按左臂六项再右臂六项构成 12 维 observation.state 和 action。每条训练样本使用从臂实测状态；action 保存映射及限制后实际发出的目标，另存原始主臂命令用于追溯。两从臂统一时钟、统一调度，相机由一个采集管理器持有。")
    p(d, "从 6 维改为 12 维时，显式更新 input_features、output_features、feature names、目标数据统计量、processor 与 padding mask。核查版本 make_policy 仅在 input_features 为空时自动填充，不能假设旧 6 维输入配置会被数据自动覆盖。[S3][S4]")
    head(d, "必须通过的离线检查", 2)
    bullets(d, [
        "关节顺序、左右拆分、主从映射和归一化逆变换用已知数值验证；每次 episode 开始清空旧动作队列。",
        "驱动可用上一帧替代异常位置读数。增加原始值、有效性和最后有效测量时间；替代值不得刷新测量时间。拒绝无效或陈旧状态、NaN、Inf 及超时命令，按实测范围限制动作变化率。",
        "当前电机文件关于 CMD 56 是否作用于 CMD 97 的注释不一致。核对匹配固件并做小幅低速实测，未验证前不把该参数当成已生效的限速。",
        "双臂接近共同工作区之前，完成碰撞区域、线缆和夹爪接触风险检查；用户在场验证停止机制。",
    ])

    page(d, "4 接入三路视觉并检查时序")
    table(d, ["采集名称", "模型名称", "图像含义"], [
        ["external_rgb", "observation.images.camera1", "ZED Mini 选定一侧 RGB 全局视角"],
        ["left_wrist", "observation.images.camera2", "左从臂腕部相机"],
        ["right_wrist", "observation.images.camera3", "右从臂腕部相机"],
    ], [1.25,2.75,3.06])
    p(d, "单臂初测使用全局视角和该臂腕部视角，缺失相机通过所选版本明确支持的 empty camera 机制处理，或显式配置对应视图。不要用另一相机的重复图像假装缺失视图。双臂阶段再固定上述三路顺序；训练与部署使用同一映射。")
    p(d, "ZED Mini 可通过 UVC 获取左右并排视频，无需 CUDA；必须先按实际帧布局分离左右图像，再做颜色与尺寸处理。不得把整幅并排图拉伸成一张普通单目图。使用官方 SDK 计算深度需要兼容 NVIDIA GPU；深度不是当前 RGB 基线的默认输入。[S5][S6]")
    head(d, "采集程序的实施要求", 2)
    bullets(d, [
        "先识别稳定设备身份，再保存端口及相机角色映射。验证 BGR 到 RGB、左右裁剪、镜像、尺寸、帧率与曝光；保留一组原始帧供肉眼核对。",
        "记录设备采样时间、主机接收时间和单调时钟。对不同钟域估计偏移；若只有接收时间，明确其不能证明精确曝光同步。",
        "ZED Mini 的左右眼属于同一双目设备；它与两个腕部相机之间没有由 ZED 提供的外部硬件触发同步。统一 FPS 也不能证明同步。[S5]",
        "按控制时间选择最新且时间差受限的图像和状态。记录实际时间偏差与丢帧，不能对重复陈旧帧伪造新时间戳。",
    ])
    head(d, "建议的首轮验收", 2)
    p(d, "目标先取 20 Hz 低速桌面任务，能稳定后再评估 30 Hz。建议连续采集 10 分钟，报告每路有效 FPS、丢帧、P50/P95 图像年龄和图像状态偏差；先以偏差不超过一个采样周期作为排查阈值，再按动作速度和任务精度收紧。阈值是工程起点，不是安全认证。")
    p(d, "同步运动可用多视角都可见的标记做端到端对齐检查。双臂三路视频共享 USB 带宽，应分别排查单相机与全部同时开启的吞吐。外部相机安装变化后重新检查视野；使用几何深度或坐标变换时再做相应内外参标定。")

    page(d, "5 设计完整模块化实验台")
    p(d, "按用户要求，两个从臂与相机安装在同一实验平台。当前设计是放在现有坚固桌面上的低平台，尺寸初值 900 × 600 × 30 mm。下面的布局是待实物验证的工程方案；尚未生成最终 STL，也未确定承重等级。")
    d.add_picture(str(bench_diagram()), width=Inches(7.0))
    p(d, "图 1  模块化实验台俯视布局。原点为操作人员侧左前角；图示不表示已完成机械强度分析。", size=9)
    table(d, ["组件", "设计初值", "结构要求"], [
        ["平台模块", "150 × 150 mm，6 列 4 行", "每模块落地支承；接缝有定位与独立锁止"],
        ["机器人基座", "左中心 150,375；右中心 750,375 mm", "基座下独立支承，孔位按实物；使用原厂可靠固定方式"],
        ["龙门架", "宽约 800 mm；相机高度初值 650 mm", "双立柱、三角撑、横梁分段防转连接"],
        ["中央操作区", "先覆盖两臂可达区域的一部分", "按实测可达空间确定，避免先假定双臂互不碰撞"],
    ], [1.1,2.7,3.26])
    p(d, "平台主要把载荷直接传到现有桌面，避免依赖长跨度打印板。桌边固定、防滑和抗倾覆仍需验证；桌面空间足够不代表能承受动态载荷。记录机械臂、夹具、相机和最大计划载荷。")

    page(d, "6 实现无螺丝相机固定和打印交付")
    p(d, "ZED 托架采用底部承托、后侧定位和滑入锁片，锁片用打印插销防退。托架通过防转燕尾连接安装在角度块上；角度块与横梁用插销锁定。光学窗口前方完全开放，USB 接头保留插拔及弯曲空间，线缆另夹在横梁上承受拉力。")
    p(d, "以官方 STEP 和实物检查相机轮廓、长宽高方向、凸起与接口位置。官方标称包络 124.5 × 30.5 × 26.5 mm 仅供起点，不可直接当成最终夹持内腔。接触垫可用 TPU；无该材料时重新设计可更换垫片，不压迫镜片。[S5]")
    head(d, "给 Claude 的 CAD 任务", 2)
    bullets(d, [
        "使用可参数化 CAD。分离相机托架、锁片、止退销、角度块、横梁段、立柱段、支撑脚、三角撑、平台模块、基座转接件及线夹。输出源文件、逐件 STL 和装配图。",
        "以 configs 和 cad 中的 JSON 为初始参数，先补齐基座固定接口、相机插头包络、材料和喷嘴。不要靠缩放整个 STL 修正孔位或夹持间隙。",
        "同一连接做每侧 0.2、0.3、0.4、0.5 mm 间隙小样。先打印小样、托架和一组结构连接，再批量打印；12 台机器的材料、喷嘴、收缩和标定差异要记录。",
        "把受力路径放在层内，避开使插销或卡扣主要沿层间剥离的方向。优先可替换锁件，避免要求大幅弹性变形的一次性细卡扣。",
    ])
    table(d, ["打印事项", "项目起点与限制"], [
        ["H2D 打印范围", "单喷嘴 325 × 320 × 325 mm；双喷嘴公共范围 300 × 320 × 325 mm；350 mm 总范围不能当作普通单喷嘴宽度。[S9]"],
        ["拆件上限", "优先控制单件在 280 × 280 × 280 mm 内，留出 brim、接缝和实际切片限制的余量"],
        ["材料与参数", "结构件候选 PETG；0.2 mm 层高、6 道墙、35% 填充只是首轮试验值；按材料与受力调整"],
        ["网格验收", "毫米单位、封闭可流形、正体积、无自交；独立零件分开导出；检查 Bambu Studio 分层预览"],
    ], [1.2,5.86])
    p(d, "先用替代载荷验证平台滑移、倾覆、连接退出、长时间蠕变和相机视角漂移；再装相机，最后在用户现场监督下做机械臂低速运动测试。未通过时禁止标注可承载实机或可直接批量使用。打印件可切片与实物可安全使用是两项验收。")

    page(d, "7 采集可用于迁移评估的数据")
    p(d, "先采 5 到 10 条完整试录，用于检查视频、时序、单位、动作标签和 episode 边界。正式采集按每个简单任务至少规划约 50 条训练示范，再另外保留验证及实机测试；官方约 50 条只是起点，不能保证双臂任务数据足够。[S2]")
    head(d, "保存的数据契约", 2)
    table(d, ["字段", "含义与检查"], [
        ["observation.state", "从臂当前实测状态；单臂 6 维、双臂 12 维；与关节名称一一对应"],
        ["action", "当前观测之后实际发出的从臂目标命令；保留原始主臂命令和限制前值用于审计"],
        ["RGB 和时间戳", "原始视图身份、帧时间和接收时间；主模型输入保存固定的颜色和裁剪处理"],
        ["task 与 episode", "真实执行的自然语言任务、起止时刻、任务结果、人工干预和异常原因"],
        ["元数据", "设备固件、标定版本、相机位置、材料物体、采集人、软件版本和随机划分清单"],
    ], [1.4,5.66])
    head(d, "示范与分布设计", 2)
    bullets(d, [
        "每条轨迹包含完整任务，不将复位过程混为目标动作。按计划覆盖物体位置和姿态，保持可复现的照明与相机安装。",
        "失败示范、人工接管和中断保留标签。初版行为克隆使用干净成功示范，失败日志用于诊断，不无标签混入。",
        "按完整 episode 和采集会话分组划分。不得随机拆帧导致相邻帧跨训练测试；新位置泛化需整组留出。",
        "归一化统计只由训练部分计算。10、25、50 条训练子集须嵌套、分层取样，保证变化来自数据量而非随意更换任务分布。",
    ])
    head(d, "数据质量检查的交付", 2)
    p(d, "提供 schema 报告、每关节分布与饱和比例、时间偏差分布、丢帧/重复帧统计、若干完整可视化轨迹、任务标签清单和拆分文件。导出的 LeRobot 数据须能被训练端加载，并完整还原原始样本的状态与动作含义。")
    p(d, "估算存储时先量测一分钟真实录制文件大小，再外推到计划总时长。优先传输本项目需要的目标数据与固定模型，不下载全部社区数据集。训练数据或模型是否公开，由用户决定。")

    page(d, "8 制作 Colab 训练与恢复流程")
    p(d, "Notebook 按环境诊断、数据准备、特征映射、模型加载、短训练、正式训练、恢复测试和导出分格组织。每格写明输入、输出和失败时如何诊断。先在当前 GPU 上测试小 batch，训练精度按实际硬件能力选择。")
    table(d, ["阶段", "必须完成的动作", "通过证据"], [
        ["环境", "记录 Python、GPU、VRAM、驱动、PyTorch；安装固定源码版本", "环境报告、pip check、依赖锁"],
        ["数据", "验证 metadata、episode 划分、颜色与时间戳", "一批可视化样本和 schema 检查"],
        ["适配", "目标 input/output features 与训练统计更新；三路图像映射固定", "参数来源、形状、processor 检查"],
        ["短训练", "项目起点为 batch 1 到 4、约 200 次更新；按显存调整", "有限 loss 和梯度、权重发生合理变化"],
        ["正式训练", "固定比较预算；从验证结果选 checkpoint", "完整配置、日志、种子、耗时及显存"],
        ["恢复和导出", "中断后恢复训练；独立进程重新加载", "恢复步数、处理器一致和样本重放通过"],
    ], [1.05,3.45,2.56])
    head(d, "必须防止的配置错误", 2)
    bullets(d, [
        "基础模型的 6 维特征与原训练统计不能直接用于双臂 12 维目标。创建目标数据 processor，检查标准化与反标准化往返；保存完整预处理和后处理文件。",
        "检查 missing keys、unexpected keys、实际训练参数和每层梯度；不要用 strict=False 掩盖加载失败后声称已使用预训练。",
        "先证明 FP32 或合适的混合精度流程能更新可训练权重。不要因节省显存而无检查地把全部可训练权重永久降精度。",
        "当前 8GB 本地显存优先用于部署验证。Colab GPU 类型未知前，不照抄教程 batch 64 或 A100 耗时估计。",
        "不要盲目复制模型卡的通用参数。以固定版本实际 CLI 为准，检查 push_to_hub、日志服务、精度与断点恢复的有效字段。",
    ])
    p(d, "同一模型导出包包含权重、目标特征配置、processor、训练统计、相机映射、关节顺序、动作表示、训练配置、源码 commit 和模型 revision。存储 checkpoint 时采用完整写入后替换，避免中断留下损坏的 last。")

    page(d, "9 本地部署与实机评估")
    p(d, "部署依次通过离线样本推理、只生成命令的影子模式、用户在场的小幅低速运动、单臂任务和双臂任务。影子模式必须没有串口写入与隐含启用力矩，不能只把速度设置为零；当前配置中的零可能表示无限速。[S3]")
    head(d, "控制循环", 2)
    p(d, "使用新鲜观测生成动作块，按统一节拍执行经过验证的限制器输出。初期执行较短 horizon，避免长时间不看新图像；记录图像采样到执行的端到端年龄、队列长度和过期动作。每次复位清空队列，断连或数据失效进入经现场验证的停止状态。")
    p(d, "首先本地同步运行并测量瓶颈；有证据需要时再实现异步或 RTC。异步合并必须有时间戳、动作有效期和超时处理。不要把公共 Colab 会话作为首版真实硬件控制回路。")
    head(d, "统一评价协议", 2)
    table(d, ["指标", "记录方式"], [
        ["完整任务成功率", "预先定义二元成功标准和超时；报告成功次数与总次数，人工接管计失败"],
        ["部分完成", "可另记抓起、放置等子任务分数；不能把部分得分当完整成功率"],
        ["时间与延迟", "任务完成时间、推理耗时、端到端观测年龄及执行抖动的 P50/P95"],
        ["异常", "碰撞、滑移、夹空、掉落、接管、超时、视觉遮挡与硬件故障逐条标注"],
        ["样本效率", "相同测试条件下，比较 10、25、50 条目标训练示范的表现"],
    ], [1.5,5.56])
    p(d, "项目起点：每组每任务至少 20 次分层、打乱顺序的实机尝试，正式研究尽量做 3 个训练种子。报告二项置信区间与种子间差异；资源不足时明确属于先导结果。训练验证用于选模型，最终测试集不可反复用于调参。")
    p(d, "建议首轮工程目标为一个固定简单任务达到 20 次中至少 16 次完整成功，且无碰撞和失控。它只是进入下一阶段的工程条件；不能替代 A/B 对照，也不能把它写成预期已经达到的结果。")
    p(d, "最终报告必须说明：测试的是哪一台臂、哪些物体与位置、是否换相机、是否使用目标数据、是否为双臂协作，以及失败与人工干预。视频展示必须有完整测试清单支撑。")

    page(d, "10 按阶段提交并接受审查")
    table(d, ["阶段", "Claude 交付", "阶段完成证据"], [
        ["M0", "硬件清单、接口与环境审计", "确定设备角色；代码可导入；不触发运动"],
        ["M1", "参数化 CAD、逐件 STL、装配图、打印说明", "网格与切片通过；小样和替代载荷验证"],
        ["M2", "单臂与双臂适配器、相机采集", "单位和方向通过；时序报告；停止验证"],
        ["M3", "LeRobot 数据和检查工具", "完整轨迹可视化；按 episode 拆分；统计不泄漏"],
        ["M4", "Colab notebook、模型与恢复流程", "短训练、权重更新、恢复、重载均有日志"],
        ["M5", "本地部署与 A/B/C 评估", "固定条件实机测试和完整失败记录"],
    ], [0.65,3.35,3.06])
    p(d, "Claude 每阶段更新 review/claude_handoff.json。监督者读取改动和证据，按问题编号提出可操作修改与复查条件。例行离线工作持续推进；需要测量、插拔、遥操作或真实运动时明确请用户现场协助。")
    head(d, "当前只需用户继续补充的事项", 2)
    bullets(d, [
        "两套设备的主从角色与标签，当前是否已能正常遥操作，以及固件版本或厂家安装资料。",
        "两个从臂底座的固定方式和接口尺寸，USB 插头与相机接触部位尺寸；后续用测量表逐项填写。",
        "腕部相机型号、可用打印材料与喷嘴；已有桌面是否稳定、可采用何种固定方式。",
        "第一项目标任务，以及 Claude Code 还是网页 Claude。未知信息可暂留空，不阻塞离线审计。",
    ])
    head(d, "可直接交给 Claude 的起始任务", 2)
    p(d, "阅读本文件、审查记录、CLAUDE.md 和 references/source_manifest.json。先提交 M0 环境与接口核查，解释初始问题 R01 到 R08 的状态；随后实现参数化平台与 ZED 无螺丝托架，先输出可试装小样。实现任何代码时区分静态检查、离线执行和实机验证，附文件路径、命令、日志及结果；不要把未做的验证写成通过。")
    p(d, "本次用户已明确的电脑、GPU、打印机和实验台范围保存在 configs/hardware_inventory.json。不要重新询问已提供的信息。")

    page(d, "11 来源与证据定位")
    p(d, "本节链接为原始资料。用户提供的四份核心参考分别用于方法、软件用法、硬件接入和权重来源。源码快照保存在 references；动态网页内容可能变化，执行前按记录版本核查。")
    sources = json.loads((ROOT/"references/source_manifest.json").read_text(encoding="utf-8"))
    for s in sources["sources"]:
        link(d, s["id"] + "  " + s["title"], s["url"])
    head(d, "关键源码位置", 2)
    table(d, ["本地快照", "核查重点"], [
        ["nexarm_pyproject.toml", "依赖组、Python 版本、CLI 注册"],
        ["nexarm_motors.py", "六维顺序、原始值范围、映射、速度与固件注释"],
        ["nexarm_follower.py", "connect、calibrate、send_action、disconnect"],
        ["nexarm_policy_factory.py", "input_features 更新条件与预训练加载"],
        ["nexarm_smolvla_processor.py", "目标数据统计、归一化及逆变换"],
        ["smolvla_base_config.json", "三路图像、6 维特征、32 维填充与动作块"],
    ], [3.3,3.76])
    p(d, "以上源码快照保留原许可证信息，仅供核查，不应作为已经安装且可直接执行的机器人软件。references 中的 PDF 是用户指定论文的参考副本。")
    p(d, "阅读顺序：先读本指导第 1 到 4 节定义实验和接口，再读第 5 到 6 节做机械设计，第 7 到 9 节执行数据训练评估，按第 10 节提交证据。")
    path = ROOT/"01_Claude实施指导.docx"
    d.save(path)
    (ART/"guide_text.txt").write_text("\n\n".join(TEXT), encoding="utf-8")
    return path


ISSUES = [
    {"id":"R01","priority":"P1","type":"已确认文档代码不一致","title":"安装依赖组缺失","evidence":"README 推荐 nexarm extra；本次 pyproject.toml 未定义该组，存在 hardware、training、smolvla。","action":"用实际存在的依赖组安装并记录 pip check 与导入结果；修正文档或最小补丁。","close":"固定环境下 import、配置解析和离线样本运行通过。"},
    {"id":"R02","priority":"P1","type":"需要固件核查","title":"速度限制语义存在冲突","evidence":"nexarm_motors.py 常量处称 CMD 56 不用于 CMD 97，write_motion_params 文档称其应用于每次 CMD 97。","action":"比对实机固件并用独立软件变化率限制；确认 speed 0 的无限速语义。","close":"固件依据和小幅低速实测日志一致。"},
    {"id":"R03","priority":"P1","type":"已确认接口行为","title":"连接和校准不能当成纯读取","evidence":"follower.connect 调用 configure 启用力矩；calibrate 写默认范围；disconnect 默认可关闭力矩。","action":"离线探测不连接臂；建立现场使能和停止流程；测量个体限位。","close":"无隐含运动的探测脚本、限位表、现场停止与重力处置验证。"},
    {"id":"R04","priority":"P1","type":"待防范实现错误","title":"主从映射可能重复","evidence":"leader.get_action 已调用 map_leader_to_follower；肩关节镜像、夹爪重映射在驱动中完成。","action":"明确定义原始主臂、映射目标、实测从臂三种量；转换只执行一次。","close":"已知样本单元检查和用户现场方向核对。"},
    {"id":"R05","priority":"P1","type":"待验证适配","title":"双臂特征与归一化继承错误","evidence":"基础模型输入输出为 6 维；双臂计划为 12 维；make_policy 仅在 input_features 为空时自动生成。","action":"同步更新目标 features、名字、训练统计和 processor；检查 padding 与加载键。","close":"12 维 batch、逆变换、保存重载和左右拆分通过。"},
    {"id":"R06","priority":"P2","type":"研究证据边界","title":"任务成功和迁移证据不足","evidence":"论文没有 NexArm 实机结果；Table 2 仿真 SmolVLA 无机器人预训练。","action":"设置 A/B 对照；按完整 episode 拆分；报告实机成功次数和失败。","close":"固定评估协议与独立测试结果齐全。"},
    {"id":"R07","priority":"P1","type":"实物验证待完成","title":"实验台和托架尚未验证","evidence":"共用实验台范围已确认；底座接口、材料和相机实际包络未测；当前只有设计参数。","action":"完成参数化 CAD、STL、间隙小样、切片和替代载荷试验。","close":"几何检查、试装、静态稳定及低速动态记录齐全。"},
    {"id":"R08","priority":"P2","type":"采集能力待验证","title":"多相机同步不能靠同 FPS 推定","evidence":"ZED Mini 与腕部相机没有由 ZED 提供的外部触发同步；接收时间也不等于曝光时间。","action":"记录钟域、时间偏差、图像年龄与丢帧，验证 USB 吞吐。","close":"连续采集报告和多视角可见运动对齐检查通过。"},
]


def review():
    global TEXT
    TEXT = []
    d = make_doc("SmolVLA NexArm 交流与审查记录")
    d.add_paragraph("SmolVLA NexArm\n交流与审查记录", style="Title")
    p(d, DATE + "  |  v0.1  |  初始审查台账")
    p(d, "本文件用于用户、Claude 和监督者交换进展、发现问题及验证整改。审查以实际文件和可重放证据为准；当前记录的是准备阶段与上游代码审计，不是 Claude 已经完成实施的证明。")
    head(d, "用户已确认的决定", 2)
    table(d, ["主题", "决定或事实"], [
        ["设备", "两套 Hiwonder Advanced Kit；ZED Mini；两个从臂腕部相机"],
        ["计算与打印", "Windows 11 26H2；RTX 4060 8GB；Google Colab；12 台 H2D"],
        ["实验台", "相机和两个从臂共用完整实验台；现有桌面空间足够"],
        ["固定要求", "ZED Mini 无螺丝；平台与支架应提供可打印零件"],
        ["核心参考", "SmolVLA 论文、LeRobot 教程、Hiwonder 仓库、smolvla_base"],
    ], [1.45,5.61])
    head(d, "初始状态", 2)
    p(d, "已完成：资料核查、源码快照、文档、硬件清单、平台设计参数和问题登记。未完成：实际机器人连接、遥操作确认、最终 CAD/STL、打印试装、数据采集、训练和实机评估。监督对话建立后可据新证据更新本记录。")
    head(d, "审查分类", 2)
    p(d, "P1 表示会影响真实运动、数据语义或基本运行，应在相应阶段放行前解决；P2 表示影响研究可信度或系统质量。问题类型明确区分已确认代码行为、文档冲突与待验证风险，不把风险写成已发生故障。")
    p(d, "当前建议状态为允许继续离线准备；真实运动与带实机承重不具备放行证据。该状态只约束对应现场步骤，不阻止 Claude 继续编写代码、设计和检查。")

    page(d, "1 初始问题记录一")
    for item in ISSUES[:4]:
        head(d, item["id"]+" "+item["title"], 2)
        p(d, item["priority"]+"  |  "+item["type"]+"  |  状态 待处理", bold=True, size=10)
        p(d, "依据："+item["evidence"])
        p(d, "整改："+item["action"])
        p(d, "关闭条件："+item["close"], size=10)

    page(d, "2 初始问题记录二")
    for item in ISSUES[4:]:
        head(d, item["id"]+" "+item["title"], 2)
        p(d, item["priority"]+"  |  "+item["type"]+"  |  状态 待处理", bold=True, size=10)
        p(d, "依据："+item["evidence"])
        p(d, "整改："+item["action"])
        p(d, "关闭条件："+item["close"], size=10)

    page(d, "3 交流流程与提交模板")
    p(d, "Claude 完成一个可检查的阶段后更新 review/claude_handoff.json。监督者检查对应提交、配置与日志，给出通过、需修改或等待现场证据的结论。Claude 回复时说明每个问题的修改位置与复查结果，不能仅回复已解决。")
    table(d, ["提交字段", "必须包含的内容"], [
        ["阶段与变更", "阶段编号、日期、文件列表；有 Git 提交时提供 commit"],
        ["执行证据", "原样命令、平台、退出码、日志路径；是否实际连接硬件"],
        ["结果范围", "静态检查、离线执行、模型训练、实机任务各自的状态"],
        ["未解决项", "问题编号、失败现象、已尝试方法、所需现场信息"],
        ["下一步", "明确下一项交付及其完成条件；仅列必要用户协助"],
    ], [1.4,5.66])
    head(d, "监督回复模板", 2)
    p(d, "审查日期：____    阶段：____    对应文件或 commit：____")
    p(d, "结论：通过／需修改／等待现场证据。证据范围：____")
    p(d, "问题编号与严重度：____。具体位置：____。可复现现象：____。修改要求：____。复查方法与关闭条件：____。")
    head(d, "本次交流记录", 2)
    p(d, "用户提供设备商品标题和四份主要参考。随后确认实验台承载相机和两个从臂，现场为 Windows 11 26H2、RTX 4060 8GB，可使用 12 台 H2D，桌面空间充足。实施方案据此更新为本地采集部署、Colab 训练和桌面承托的模块化共用平台。")
    p(d, "待补充：设备标签和固件、遥操作是否已正常、机器人底座接口、腕部相机型号、材料与喷嘴、首项任务、Claude 的运行方式。无需再询问已提供的电脑、GPU、打印机和台面范围。")
    p(d, "监督对话不会自动读到外部 Claude 的网页聊天，也不能保证无人触发时持续运行。Claude Code 写入共享目录后，用户可在监督对话请求审查；网页 Claude 的输出由用户转交。")
    result_path = ROOT/"review/supervisor_first_review.json"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8-sig"))
        page(d, "4 独立监督审查")
        p(d, "下列内容来自已创建监督对话的首次审查，按实际证据保留。")
        p(d, str(result.get("summary", "")))
        for item in result.get("findings", []):
            head(d, str(item.get("id",""))+" "+str(item.get("severity","")), 2)
            p(d, str(item.get("issue","")), size=10)
            p(d, "修改要求："+str(item.get("requested_change","")), size=10)
        p(d, "原始审查位置与完整证据见 review/supervisor_first_review.json。")
    path = ROOT/"02_交流与审查记录.docx"
    d.save(path)
    (ART/"review_text.txt").write_text("\n\n".join(TEXT), encoding="utf-8")
    (ROOT/"review/initial_issues.json").write_text(json.dumps({"date":"2026-11-28","issues":ISSUES}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    for path in [guide(), review()]:
        print(path.name, path.stat().st_size)
