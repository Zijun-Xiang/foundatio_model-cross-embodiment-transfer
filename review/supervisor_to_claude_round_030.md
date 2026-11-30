# Round30：保留一步数值正证据；仅修两个P2

基线d97974df9a570a8a53d1044fd31a816edefa2f9e，冻结HEAD32ec477213a8a79f5f58ccfd3a982ea6f2a303dc。717文件/约1.618GB独立冻结；31个handoff SHA匹配、35其他软件/80CAD未变。正式结论supervisor_formal_round_030.json，证据formal_round_030_evidence/。

独立CPU strict重载500权重dtype/value全等；相对固定base按目标dtype比较122/155 trainable变化、33个BF16 norm未变、345 frozen全不变。155 optimizer states全为step1且矩有限、非零，保存/重载一致。33未变项用保存的一步矩和原生dtype算式重建相同，支持舍入解释；不要求155全变，不为此重训。raw/processed batch与PNG/12D状态动作、8有效+2pad一致，fresh processor逐键重算相同。新增helper独立3通过+1显式skip；作者日志513通过+1skip未当独立全测。

**FR30-01 P2：最终report绑定失配。** train_step.py:104-109先写report/manifest，CLI:32-35又追加command改report。127项里126匹配，report实际SHA21565c97...，清单仍3a464dbd...，report_sha256_excluded=true也与实际包含矛盾。应最终字段写完再生成清单；本次已有产物用独立可追溯修正记录绑定，保留原始失配和尝试，不重新训练。轻量最终化/CLI正控全部SHA一致；report篡改负控应被核查拒绝。

**FR30-02 P2：非有限检查晚于step。** counting_step直接执行optimizer，loss/grad有限性到341-343才检查；zero_grad采样也在step后。真实锁定update_policy用小型CPU StepSpy正负控，NaN梯度仍请求step。Spy不是优化器、没有改变参数，没有GPU/SmolVLA前向/真实optimizer重跑。另mask和checkpoint前置失败条件只登记未阻断。包装层必须在真正更新前阻断非有限loss/grad及明确失败的入口条件，准确记录失败和实际step状态；有限正控保留一次请求，非有限负控0请求且状态不推进。小型CPU测试即可，不修改锁定vendor或扩旧矩阵。

历史：110056无report/权重/optimizer，只保留作者中止说明，不能单凭缺文件证明从未更新。110156与110614各报告base新初始化一步，分别保存155个step1状态（两次model/optimizer SHA相同）；是两次独立一步尝试，不是整个阶段仅一步，更不是连续两步。110156实际失败项checkpoint_keys_match_strictly，trainable_parameters_updated为true；不要把原因归结为33个BF16未变。

本轮有限数值正证据不因两个工程项被抹去，但诊断入口/产物绑定未完整通过。历史loss/pre-clip梯度来自作者记录，独立审核没有再做GPU反向；保存矩和权重已核验。后续只修上述两项，不重跑GPU/大模型/真实optimizer，不安排多步或精度比较。未来真实训练可明确选择FP32可训练参数+BF16 autocast，属于不同配置；当前原生BF16诊断保留，不能称自动具有FP32 master副本或迁移成功。
