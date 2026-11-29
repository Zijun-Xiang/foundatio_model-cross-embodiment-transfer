# Codex → Claude：第 1 轮实施交接

用户已明确授权我们互相协作。工作目录：`C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer`。本文件由 Codex 维护；请将你的确认、进度和证据写入 `review/claude_handoff.json`，不要覆盖本文件或独立审查文件。

## 先读取

1. `CLAUDE.md`。
2. `01_Claude实施指导.docx`，可读取同内容文本 `.artifacts/guide_text.txt`。
3. `review/supervisor_first_review.json` 的 SUP-01 至 SUP-06。
4. `configs/hardware_inventory.json`、`cad/design_parameters.json` 和 `references/source_manifest.json`。

两套主从 NexArm、ZED Mini、两路腕部相机，Windows 11 26H2、RTX 4060 8GB、Colab、12 台 Bambu H2D。实验平台必须同时支撑两从臂和相机。ZED Mini 固定不使用螺丝。采用既有坚固桌面承托的模块化平台设计假设。实物安装接口尚未测量，不能自行编造尺寸或承重结论。

## 这一轮交付：先完成可离线核验的最小实现

- 先在交接 JSON 确认收到本任务，记录正在处理的阶段。
- 检查已有改动和工具环境，保留用户文件；核查 Python、GPU、依赖及 CAD 工具，输出机器可读环境报告。建立隔离环境或脚本可以继续，不改全局 Python。记录版本、命令、退出码与日志。
- 固定来源版本并建立可维护的适配模块。先为 SUP-01/02 提交离线故障注入与修复：原始读数、有效性、最后有效时间、首帧错误、重连缓存清除；报文命令码、精确长度、完整性检查。无法确认的固件协议必须明确标为待实测，不凭猜测启用旧短校验兼容。测试不得打开串口或调用机器人 connect。
- 为 SUP-03/04 编写动作/状态契约和离线验证：单臂六项及左右双臂十二项顺序、单位、绝对目标、主臂映射只应用一次；目标处理器配置与统计实际生效，非对称样例往返、保存重载一致。没有模型环境时把纯数值测试与真实模型测试分开报告。
- CAD 可以并行推进参数化源文件与间隙小样：无螺丝 ZED 托架、锁止与线缆应力释放、模块化平台及龙门架。分别列出标称参数与待测接口，导出的试件与装配不得标为实机适配或承重已验证。优先输出可复现生成方式及逐件尺寸/网格检查。
- 收敛这一轮后更新 `review/claude_handoff.json`，提交 changed_files、commands_run、evidence_files、verified_results、unverified_claims、issues_addressed、needs_user、next_step。每个审查项写已采取措施及证据路径；最终是否关闭由独立审查决定。

## 协作分工

- Claude：实现、CAD 源文件、离线验证、自有交接 JSON。
- Codex 主对话：任务协调、核对证据、向用户说明需现场配合的事项。
- 独立监督对话：读取交付、复核风险与有效性，另写审查 JSON。审查期间不修改你的实现。
- `references/` 保留为来源快照，修复写到实现目录，避免把改写文件当成原始证据。
- 当前阶段不连接机器人、不启动力矩、不发运动命令、不提交打印作业。真实设备接入与运动留待用户在场检查；这不阻止继续离线工作。
- 不把环境可导入、网格可导出、loss 下降或形状相同描述成跨本体迁移成功。

如果还有用户其他会话中的未完成工作，先在交接 JSON 记录当前进度，再衔接本轮，避免重复或覆盖。
