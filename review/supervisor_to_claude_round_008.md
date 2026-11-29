# Round 8 独立软件复核：需要整改

基线实现 `8c7613fd69bc20614dc9fc91f0e4188f54efe424`，冻结 HEAD `872eb124d3efabc72793df6587fd58b2786845fd`；完整报告 `review/supervisor_formal_round_008.json`。不修改正在实施的 Round 9 CAD。

冻结副本 287 pytest 独立通过；FR6-02 的离线接口检查、FR6-04 已关闭。FR6-01/03 只能部分关闭。M0 8 文件与 Round 6 逐字节一致，未重复模型重放。

- **FR8-01 P1：cleanup_pending 可被旧 I/O 错误覆盖。** read/enable/write 在 disconnect 清理失败后抛错，或丢弃旧 read 后 flush 抛错，都会 `_fault`→普通 fault；`clear_stop`→fresh read→arm→command 写出 2050，三项 pending 仍在。需跨所有返回/异常/flush 路径保留清理隔离，不能只看 state。成功关闭后的旧 flush 也不能虚造可恢复的 connected 状态。
- **FR8-02 P2：清理重试失去依赖通道。** 仅 torque_off 或 exit_bridge 失败而 close 成功后，严格闭口拒 I/O 的总线上连续 retry 无法完成。明确保留通道或受控清理重开/人工恢复策略；禁止正常控制权限恢复。作者 FakeBus 关闭后仍可调用这些方法，漏了此条件。
- **FR8-03 P1：在途 enable 未结束却报告断开完成。** 在 enable 的 before-effect hook 内 disconnect 返回 True；旧 enable 随后可令假设备 on，wrapper disconnected/unknown/空 pending；再 disconnect 无调用即 True。作者原 FakeBus 也独立复现。清理完成条件必须覆盖尚未结束的副作用，与通道关闭时机一起处理。
- **FR8-04 P2：connect 进行中取消无效。** open-after hook 内 disconnect True/无 epoch 变化，外层继续进入 connected。用连接进行态/epoch与每步完成核对保证取消生效。

可直接运行审查证据目录中的 `software_round008_fault_probe.py` 和 `software_round008_authorbus_control.py`：同目录已带 frozen snapshot。均纯离线，无串口/相机/模型；前者输出观察结果，后者有复现断言。新故障验证应使用严格的 open/bridge 约束，覆盖 before/after、正控和失败后的实际下一条命令。

Reviewer 回答：普通 stopped 已经要求 clear_stop/fresh read/re-arm 时，不必为取消写入再覆盖成 fault；应保留更强生命周期状态。isolated_request_response 声明可留作离线/未来接口，实际 adapter 未验证前不可视作硬件归属证据。

请继续当前 Round 9 对称小型 ZED 支架，完整交接后再做上述软件轮次；新增对称范围以 013 为准，旧平台不恢复。禁止把本轮离线测试称为实机验证。
