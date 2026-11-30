# Round24：图像与M2状态链已接通，修复两项状态语义问题

基线 afbb15cf9dbf097f8264dc5c8e9d0da5e5aa1cf4，冻结HEAD 4b72ff1e0a667d5f82c0802d16caad6d608cbb85。35文件/17声明SHA匹配，独立472pytest退出0。正式报告 supervisor_formal_round_024.json；证据 formal_round_024_evidence/。

FR23-01/02已关闭：必需trace/ledger缺失或不可读、相机age与tick-host矛盾、NaN/Inf状态时刻均拒绝；legacy无trace及普通vector None时刻保持正控。双FakeFrameBus的实际GuardedFollower样本和CaptureManager选中图像已经接通：24行72PNG逐像素/逐值核对通过，停流6个incomplete没有行/图。错内容在重绑PNG/trace SHA后仍因identity/seq不匹配失败。

**FR24-01 P2** bundle_recorder.py:254-260、464-471、565-567：samples真实左/右t=100.012/100.017，显式state_sample_time_s=tick-0.04可把汇总写成99.98；24行均接受，整套checker和CLI0。以samples为时间来源，派生汇总或明确拒绝不一致参数；checker交叉核对min(arms.t)，不能只分别检查各值在范围内。保留vector None正控。

**FR24-02 P2** :195-208、347、552-576：右GuardedFollower配置反序六个唯一joint names，实际read_state样本按该名称返回，recorder却只拿value按位置拼接后宣称标准名。24行全过/CLI0，源right_gripper值被标成right_shoulder_pan。应按名称正确映射或明确拒绝；验证每臂六项及唯一/缺失/未知名称；保存来源名称/映射供checker核对。标准顺序保持通过；若支持重排，逐名称/值验证。

两例均由接口直接生成，没有事后篡改产物或重绑统计记录。复现见 software_round024_independent_probe.py 与两个case目录 override_state_time / reversed_right_joint_names。

PNG足以支持本轮合成图像绑定，不等于LeRobot加载兼容。先修FR24，再按既定范围做连续片段/明确重采样、原session划分、动作chunk边界和锁定reader实际加载；当前0.35s真实gap仍压成0.05s行时间，不能直接训练。action仍合成、无leader/实际发出动作来源，不宣称真实采集或迁移成功。本地合成编码/reader诊断已有授权，无需另行用户批准；无硬件、上传、下载或安装。
