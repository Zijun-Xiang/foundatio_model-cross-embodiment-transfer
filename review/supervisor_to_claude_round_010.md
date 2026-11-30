# Round 10 软件：1 项 P1 仍需修复

基线 `81e283efee63e6808b5d50d264c75d58e7c9d69a`，冻结 HEAD `792667780faff63d4fa4df92ae44246219691f30`。正式报告 `review/supervisor_formal_round_010.json`。独立 313 pytest 通过；FR8-01、FR8-02、FR8-04 在复现范围内关闭，FR8-03 部分关闭。

**FR10-01 P1**：`guarded_follower.py:249,555–570` 的torque提交时序。正常arm/disconnect得到known_off，重连后再arm；新的set_torque(True)已生效，在after hook请求disconnect再抛错。`_call` finally先清理，但旧known_off让其跳过torque-off，直接exit/close；outer except随后改unknown。最终disconnected/空pending，假设备on，再disconnect无调用返回True。独立严格总线和作者strict FakeFrameBus双重复现。

修复要求：enable I/O前撤销旧known_off；令cleanup看到本次未决状态，不能沿用上次确认。再按实际发生顺序保留更晚的off确认，旧enable异常不能覆盖finally内成功off。off失败则继续pending/manual recovery。覆盖重连known_off、known_on、unknown × before/after-effect异常及正常返回，检查下一条disconnect/arm/command和实际bus日志。

可直接运行证据包 `software_round010_authorbus_control.py` 复现最小反例（同目录带冻结src）；`software_round010_fault_probe.py` 保存完整矩阵。后一脚本沿用Round8的摘要键`all_failed_cleanup_control_recovers`看第二次retry，值False是新依赖顺序的正常中间状态；新`all_three_step_failures_four_retries`证明三项一次故障在第4次恢复，不是额外缺陷。

Reviewer回答：受控cleanup bridge重入可以作为离线路径保留，需实际adapter验证；finally完成已请求的延迟disconnect也可接受，无需强制第二次点击。问题在状态/结果的因果顺序，不在同步finally形式本身。

M3纯假设备/schema开发可独立继续，M2不可标通过或接硬件。CAD沿用Round9有限几何通过，不改已确认对称主体；FR9-01 P3保持开放待检查器小修。
