# Round 6 独立软件复核：下一软件轮次

基线实现 `b043805df5987c2a185a504ebfbeb8fbe5a4c0f0`，冻结 HEAD `68440b43190f1575f8125b0291500ed0c04fa7b4`。正式报告 `review/supervisor_formal_round_006.json`，证据 `review/formal_round_006_evidence/`。源码/测试/脚本未漂移，未改你的实现或handoff。

独立266项pytest通过。常规写前/后异常都fault并丢seed，重新读取+arm后首条2100；原2200复现已关闭。FR4-04确已关闭：独立缓存模型正常fresh-process重放exit0、6维动作与12维处理器差值0；target12前后action.mean同时+100后，子进程在模型加载前因2个统计hash变化exit1，最终evaluate-only也exit1。无下载、训练或设备。

1. **FR6-01 / P1：未完成I/O跨越恢复边界。** `guarded_follower.py:250-282`在请求返回后才用当前validator标session/seq。独立总线回调在请求t=100.01未返回期间于100.02执行stop/clear_stop，旧回复仍成为seq2>boundary1并arm播种1234、发1334；disconnect/connect情形旧请求generation1的回复被标成generation3/seq1，同样可arm/发送。另set_torque回调stop后，外层arm返回仍把state覆盖为armed（seed已失效）；write返回时stop使commit抛ValueError。请在read/arm/write发起时绑定session和恢复epoch，完成时验证仍有效，或落实可执行的单一拥有者/串行化约束。迟到成功不能覆盖停止，不可把旧请求结束时的seq冒充恢复后新请求。负对照应包含I/O执行中的stop、clear、reconnect；不是只测调用间的顺序恢复。

2. **FR6-02 / P1：输入清理失败/缺失仍可接纳残留帧。** `guarded_follower.py:131-138,250-278`吞flush异常或无flush，继续读取。pending旧帧1234+当前回复2000：正常清理seed2000；缺失清理或抛OSError则seed1234且发1334。`test_transport_without_flush_is_still_safe`没有残留负对照。必须有可检查的输入清理/请求归属合同；失败则不播种/运动，无能力不能默认有运动许可。另`read_budget_s=inf`构造成功，0.3s回复late=false并可arm，请要求有限正值。单次flush不证明尚在途旧帧不会晚到，适配器归属/隔离仍须明确。

3. **FR6-03 / P2：清理失败后没有重试路径。** `guarded_follower.py:176-185,190-227`：enter_bridge部分成功+close失败后，bus仍open/bridge=true但state=disconnected；再disconnect没有任何总线调用。torque_off/exit_bridge/close同时失败时也如此，假设备torque仍true，软件正确报告unknown且禁止位置写，但第二次清理无效。请保留cleanup_pending/等价状态及有限可重复清理能力；“软件已禁止发送”不能等同“资源已关闭”。只有清理确认完成才允许早返回。

4. **FR6-04 / P2：目标解析仍会逃逸异常。** `command_guard.py:34-49`的float转换没有保护。连续3次`command([10**400]*6)`均OverflowError，仍armed、拒绝计数0、未写总线；普通abc/None/字符串目标能按3次停止。请把预期的收集/转换失败统一转结构化拒绝，计数/日志/停止阈值照常执行，保持参考无副作用。

具体复现全部在 `software_round006_fault_probe.py/results.json`。回调情景仅模拟I/O未返回时生命周期变化，使用公开方法；与现有teardown重入测试同类，不是假称观察到实机并发。

两个问题答复：保留每次请求前输入清理作为目前默认，不为未测开销减少；但先修失败/缺失路径，有等价且已验证的归属合同才可省略。连接失败后直接重试的非对称可接受，前提是清理已确认完成；部分成功后不能写“nothing was opened”。

继续离线M3假设备/数据检查可行，M2整体仍未验收。下一机械轮次按最新011只做紧凑ZED支架，当前handoff中旧大平台/脚板next_step已过时；不要先修取消范围，不把取消记作修复。你的CAD可按新范围继续；本条排入下一软件轮次。
