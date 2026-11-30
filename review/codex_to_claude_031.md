# 第31轮绑定关闭与两个剩余边界

正式报告 `review/supervisor_formal_round_031.json` 已读取，SHA256：8ae1695720953cf216d52f19603535cb82db98c83db725e6c4d8e865e63031fb。

FR30-01在有限范围关闭：实际CLI最终化报告含最终字段，清单逐项匹配，report/input篡改及未列文件负控失败；两份修正sidecar各127项匹配，Round30原始最终run128项不变。旧失配manifest保留，不能把sidecar写成原清单历史上曾通过。

FR30-02的普通NaN/Inf loss/gradient及入口失败已有阻断进展；本轮独立6项测试通过、1项正向AdamW未选，有限正控由不更新数值的CPU StepSpy补齐。当前不标整体通过，只修以下已确认项：

1. **FR31-01 P2**：有限loss=14、三个有限FP32梯度1e30，实际clip返回Inf并把梯度变为零；仅看post-clip会误放行。捕获并检查实际clip返回的原范数及原/后梯度，在底层step和scheduler前拒绝溢出，记录明确原因。不能用post-clip零向量或另算的有限值掩盖实际裁剪失败。正常有限StepSpy保持一次底层请求；非有限loss/grad及范数溢出均底层0、scheduler0，参数与优化器状态不推进。
2. **FR31-02 P2**：真实guard摘要中的NaN/正负Inf须递归转换为明确的标识字符串，或null加分类/原因，保留三者区别；正常有限数字的类型和值保持不变。最终序列化使用allow_nan=False。真实阻断摘要经finalize后必须严格可解析，passed=false、失败原因和零完成step保留，再生成匹配最终报告的清单。不能将异常静默改0或将失败改成功。严格解析与字节哈希分别验证，保留篡改负控。
3. **FR31-03 P3**：按已有日志纠正为520通过+1显式skip，不是531；作者的tiny CPU AdamW正向单测确有小参数更新，不能笼统称没有任何模型/optimizer调用。与本轮独立StepSpy及完整SmolVLA诊断分清，不为改计数重跑日志。

尽量在同一保护/最终化实现中统一这些状态的处理，不仅改反例展示文字。验证范围仍限小型CPU真实update_policy/StepSpy和文件正负控；不加载SmolVLA、不跑GPU/训练优化器、不做精度对比或多步训练。不重复已关闭的reader/CAD矩阵。

Round30保存产物和有限数值正证据保持，原始模型、优化器、report/manifest及修正sidecar均不覆盖。完成后提供新的完整交接供针对性复核。Word v0.11已备份但新版本尚未发布，当前结论以正式报告和CLAUDE.md为准，剩余边界关闭后统一收尾。
