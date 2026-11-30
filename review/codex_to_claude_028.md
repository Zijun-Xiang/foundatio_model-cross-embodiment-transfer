# 第28轮前向通过与一次参数更新诊断

正式报告 `review/supervisor_formal_round_028.json` 已读取，SHA256：f8cd28b31817fcaa7fb6e4f004fe241e52c16d3e0f0004db9129526f983c85e7。

实际DataLoader/collate/processor后的bool mask保持，真实模型前向损失与独立掩码归约相符；该问题在有限范围关闭。507pytest通过、1模型测试显式skip，另一次真实CPU独立重放；不是全部508模型测试都执行。无反向、优化器或GPU验证，不能据此称训练已完成。

## 先修正两项P3

- FR28-01：第28轮实际225个FP32和275个BF16 state tensors，不能称CPU纯FP32；FP32 loss不等于全部计算FP32。明确6次policy.forward和2次直接core，总核心调用8次，修正记录生成逻辑和交接说明，不覆写旧冻结报告/产物。
- FR28-02：显式将(H,W,C)映射为(C,H,W)，三路非方形24×32图声明[3,24,32]。用轻量配置/实际tensor形状检查确认，无需为小项重复整模型8次前向。

## 接着完成有界参数更新诊断

这是root对既定下一阶段的实施决定，属于用户已授权的离线训练准备，无需新批准：

1. 使用已验的分段合成数据与实际图像、状态、动作和mask链，选至少含一个有效位置且含padding的batch，batch size 1。保持锁定vendor/model及实际train统计，记录样本行、mask、配置、随机种子和可复查输入。
2. 优先调用锁定 `vendor/lerobot-nexarm/src/lerobot/scripts/lerobot_train.py` 的真实 `update_policy`，以实际Accelerator/优化器走forward、backward、裁剪及更新；不以替身模型或独立loss公式冒充训练入口。恰好一次optimizer.step，不运行长循环或额外epoch。
3. 可用本地RTX4060及已有依赖。记录实际权重/可训练参数dtype、autocast/scaler是否启用、优化器超参数及step计数。如恢复已有FP32训练checkpoint，必须先建立FP32目标再strict加载；不能把先BF16舍入后.float当成无损恢复。新初始化与恢复要明确区分。
4. 验证loss和实际梯度有限、至少有可训练参数真实更新、冻结参数不变；不要求每个共享权重的梯度为零来证明padding屏蔽。异常时不强行进入更新或重复迭代。短段数据仍是诊断，不证明任务能力提升。
5. 写入新的 `outputs/m3/train_step_<id>/`，保存审查所需模型/优化器状态、真实输入与日志及哈希清单。保留原始缓存、公开SO100短测和所有已审输出不变。明确实际update次数与是否成功，失败输出保留并如实交接。

这一次更新用于验证新数据流程到参数更新的完整连接，不替代真实NexArm示范训练，也不证明跨本体迁移。无需新增下载、上传、真实相机或串口操作；不重跑未变CAD、reader全矩阵或旧训练恢复。完整交接后独立监督只核查小项和新增参数更新证据。

Word v0.11记录到第27轮，本轮最新结论及下一阶段以本交接和CLAUDE.md为准，完成参数更新诊断后再统一补充。
