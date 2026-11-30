# Round31：绑定有限关闭；前置保护与失败JSON尚有边界

基线114ad4ba0e64e36be292711214471791a1099cd3，冻结HEADe34becd0065d72a72a2ba94335b1ff9c9714d6a2。595文件/19声明SHA匹配，37其他软件/80CAD不变，Round30原始最终run128项保持。正式supervisor_formal_round_031.json，证据formal_round_031_evidence/。

FR30-01有限关闭：command先入report再manifest；实际CLI早退的失败report有最终字段且verify通过，report/input篡改和unlisted文件CLI1。两个历史sidecar各127SHA全匹配，原report/manifest保留；旧manifest仍应失败，不把sidecar改写成历史成功。

FR30-02直接NaN/Inf loss/gradient已挡住：独立真实update_policy+CPU StepSpy均底层step0/scheduler0；有限正控底层1/scheduler1。入口mask/checkpoint失败已有提前return，实际无效dataset早退0步。独立仅6测试通过/1正向AdamW用例未选，正控由无数值更新的StepSpy补齐。

**FR31-01 P2（延续FR30-02）**：guard只读post-clip。loss14有限、梯度[1e30]*3逐元素有限，FP32 clip范数Inf，裁剪成[0,0,0]；guard放行底层step1/scheduler1，后置grad_norm_finite才失败。需在实际clip/step边界验证原范数/梯度，溢出时step0/scheduler0、状态不推进；保留正常与NaN/Inf正负控。不能仅取消后置检查或改文案。

**FR31-02 P2**：真实guard.summary含NaN，经真实finalize_run输出裸NaN，strict JSON拒绝，虽然manifest字节SHA能匹配。递归转换非有限值为明确null+分类/原因或标识字符串，保留NaN/±Inf区别，用allow_nan=False保证最终报告。验证阻断记录仍passed=false且0完成step、严格可解析、最终hash一致；正常数字不改成字符串或0。

**FR31-03 P3**：作者日志是520通过+1skip，自报531应按现有日志更正。tiny CPU AdamW正控确有数值step，不应笼统称没有任何optimizer/model调用；与完整SmolVLA诊断分清。更正文案不用重跑。

本轮独立没有SmolVLA加载/前向、GPU、数值optimizer更新；StepSpy只观察真实锁定入口的调用顺序。保留Round30有限数值与状态正证据。后续只用小型CPU/StepSpy与文件检查修上述两边界及文案，不扩旧矩阵、不重跑模型、不追加精度对比或多步训练。
