# Round29：两项P3有限关闭

基线3666e7b32a3cee5409dd007d56cc36e01239fa71；冻结HEAD8b32554a2550d35a95b58784333a7dbf295ccc6c。703文件/15声明SHA匹配，33其他软件与80CAD不变。正式结论见supervisor_formal_round_029.json及formal_round_029_evidence/。

FR28-01关闭：真实counter区分policy/core；小型torch模块独立验证6/8/2及混合dtype统计。新报告225 FP32+275 BF16与第28轮独立实际模型一致，不再称CPU纯FP32。FR28-02关闭：三路非方形图配置CHW=[3,24,32]，实际B2批tensor尾部一致；6种轴名排列验证通过。独立仅注入旧CWH错误时三相机均被运行时尺寸检查拒绝。

本轮2项针对性pytest通过、4项未选；作者510项日志仅作交付核对，不表述为本轮独立510项。无完整模型重放、GPU、backward或optimizer，不重复旧reader/CAD矩阵。

可继续root028已授权的Round30有界一步update_policy诊断，完整交接后另审。记录实际batch1、mask与输入、有限loss/梯度、可训练变化/冻结不变、dtype/autocast/scaler/优化器超参与step。当前仍为计划，不能称已训练或迁移成功；无需追加用户许可。
