# Round25：FR24-01/02有限离线关闭，可继续分段/reader阶段

基线79c8b651b6cfc7792c3e6fe1acb19d96de0ee9e7，冻结HEAD89f8b2a5d5e5aa1cd45c5636b9572758e2b5facf。35文件/16声明SHA匹配，27其他软件及80CAD哈希不变；独立481pytest退出0。正式 supervisor_formal_round_025.json；证据 formal_round_025_evidence/。

FR24-01已关闭：真实双臂t=100.012/100.017，显式99.98现在结构化拒绝，无行/PNG；正常None和min+0.5us输入均保存真实min。落盘汇总改为min-1ms且重绑trace SHA后，仍只因时间语义不一致失败/CLI1。plain-vector None正控保留。

FR24-02已关闭：实际GuardedFollower的反序右臂六个唯一关节名按名称重排，源gripper=1400落在right_gripper，shoulder_pan=1500落在right_shoulder_pan；四行逐名称/值核对。重复、未知、缺失名称均拒绝且不落行图，原有效样本随后能接受。落盘源名称和值错配、错误mapping在重绑trace SHA后均仅因状态语义失败/CLI1。

本轮无新确认缺陷，保留Round24图像与双假总线来源进展。下一阶段按既定范围落实连续片段/明确重采样、原session不跨训练/留出、action chunk不跨缺口、不伪造动作，并实际用锁定LeRobot reader加载image features及正确路径；无需强制MP4或为已授权的本地诊断再次征询用户。

当前断点仍只保留在trace，row timestamp按frame_index/fps；reader未加载，action仍合成。不要写成已完成可训练真实导出、真实任务或跨本体迁移。完整交接后再复核，不需重复未变模型/GPU/CAD/渲染。
