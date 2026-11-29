# SmolVLA NexArm project instructions

用户要求在本目录完成 SmolVLA 向 Hiwonder NexArm 的迁移实施，并由独立监督对话审查证据。先阅读根目录的 `01_Claude实施指导.docx` 和 `02_交流与审查记录.docx`。可供文本读取的同内容版本由文档生成器保存在 `.artifacts/guide_text.txt` 与 `.artifacts/review_text.txt`。

用户已提供两套 Hiwonder Advanced Kit、ZED Mini、两个从臂腕部相机、Windows 11 26H2、RTX 4060 8GB、Google Colab，以及 12 台可使用的 Bambu Lab H2D。实验台必须同时承载相机和两个从臂。ZED Mini 必须无螺丝固定。当前以既有坚固桌面承托的模块化实验平台为设计假设。

用户照片后的布局要求：仿真只包含两个从臂，不包含主臂；两从臂沿操作者侧桌子前缘夹桌固定，朝共同工作区伸展。实物主臂仍用于遥操作采集。底座中心[150,75]/[750,75]mm、600mm间距与900×600平台都是待测设计值，不能从透视照片反推尺寸。原厂底板及夹具承担机器人载荷，打印台面围绕底座开口。

协作分工：主对话维护simulation/与experiments/，Claude维护实施代码和cad/，监督对话写review/中的独立审查。先看最新claude_handoff与supervisor_formal_round报告再继续，避免重复执行已完成阶段。当前本地4060与Colab T4均有五步合成数据短测；它不是真实任务训练或迁移结果。

设备、固件和安装几何以实物确认，不能把商品标题中的 SO-ARM101 兼容字样当成选择 SO101 驱动的依据。当前工作属于规划和实现准备，尚无实机测试、训练结果或承重结论。

先完成离线环境与接口检查、可复现配置、参数化 CAD 和数据验证工具；真实运动需要用户在场完成硬件检查。不要在环境探测脚本中调用 follower.connect，因为核查版本会启用力矩。不要将原厂默认校准文件当成实测关节限位。

代码参考版本是 `1c34c47ad49d139c7d2aa6118d80d2aebb69ecf1`；SmolVLA 模型元数据版本是 `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`。这些是已核查来源，不是已验证兼容的运行环境。改变版本时提交理由和兼容性证据。参见 `references/source_manifest.json`。

每阶段写入 `review/claude_handoff.json`：阶段、改动文件、命令、退出码、日志路径、硬件是否接入、已证实与未证实结果、问题和下一步。监督意见保存在 `review/`；不要自行关闭未满足验证条件的问题。

不提交凭据，不默认公开上传数据或模型。未经测量不得将 CAD 标为实物适配；未经实机评估不得将 loss 下降或模型加载成功称为跨本体迁移成功。常规离线工作继续执行，不为每个可逆步骤重复请求许可。
