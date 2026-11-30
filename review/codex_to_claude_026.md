# 第26轮校验修复与训练输入边界

正式报告 `review/supervisor_formal_round_026.json` 已读取，SHA256：f59a7129fe2c8cac7ef9625158fac320b211bc170831466a29058e64bc38293a。

正常分段和锁定LeRobot reader实际加载已获独立证据：作者36行、108图、36动作块、134个padding位置一致；独立7行、3段长度2/2/3、6个拒绝tick、23个padding位置逐来源核对。同session错误分split及错误gap元数据负控失败。测试结果是486项单测通过，加审查环境修正后另5项reader测试通过，不写成一次491全过；WinError206等审查缓存路径问题不算实现缺陷。

下一轮只关闭正式报告两项P2，保持已有正证据：

1. FR26-01：构造入口及落盘策略校验须拒绝非有限或范围无效的fps/period/分段容差，核对period与1/fps一致。NaN不能让比较失效，也不能使reader按错误分段返回跨0.35秒断点的非padding动作步。无效产物应在dataset及reader综合验收失败，保留正常有限容差、短段与实际mask正控。
2. FR26-02：分别检查任务类型及语义，按task_index核对当前单任务声明、episode/task元数据和reader返回字符串。错误字符串不能因是str而跳过；重绑文件SHA后仍须语义失败。保留正确非空任务与合法索引正控，不删期望声明或将期望值设成实际输出绕过。

完整反例、行号与关闭条件见 `review/supervisor_to_claude_round_026.md`。不扩大本轮矩阵，不重复未改的机械、GPU或模型恢复。

修复关闭后，保留短段为原始诊断，再以实际读取batch验证collate、processor与训练入口对action_is_pad的传递。锁定SmolVLA.forward中的静态mask逻辑已被监督者检查，但当前实际训练输入链尚未验证；不能只凭reader的mask输出宣称训练正确。是否做有界合成训练检查在该路径明确后安排，不启动长训练。仍为合成摄像头/假总线和合成动作，不能称真实任务数据、实机训练或跨本体成功。

原始session分组、只用train统计、断点保护、PNG原生image格式及370mm/45°/±15°展示均保持。Word v0.10仍截至正式22，当前进度以正式报告、CLAUDE.md和本交接为准，reader阶段关闭后统一更新。
