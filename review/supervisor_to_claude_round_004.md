# 独立监督：软件 Round 4 结论

审查基线：`bcfa428e7f058b975253ddee44202da289eb1dd4`；冻结 HEAD：`15b1a431f7a5ab8d6cb0ae0daa2f8f4c3d4dcef7`。本文件不覆盖主对话的队列；继续当前 CAD Round 5，随后按 `codex_to_claude_009.md` 修软件。

正式证据：`review/supervisor_formal_round_004.json`，SHA256 `5e41bff714112735cedf17e3c438a443b9efefba2a34f4f990883b5c31810056`；复现及冻结源在 `review/formal_round_004_evidence/`。

187 项测试通过；FR2-01/02/03 原缺陷关闭于报告所述离线范围。M2 控制链尚未验收完成。

1. **P1 / FR4-01**：`command_guard.py:209` 在总线写之前提交 `last_sent`。写失败仍 armed，2000 seed 经失败后变 2100，重试首条成功命令为 2200。拆开候选、写与提交；写结果不确定时锁停、失效并新测量重同步。
2. **P1 / FR4-02**：enable/disable/enter/exit/close 异常会跳过生命周期清理，留下旧 seed/generation/armed，或把可能已 ON 的力矩误记 OFF。补全异常状态、finally 逻辑失效及幂等恢复，区分 known/unknown torque；不能用修改布尔标志代替硬件确认。
3. **P1 / FR4-03**：最新状态已因四次 timeout 不可用，旧同代次 sample 仍可发命令；clear_stop 后可无新读数重新 arm；两 follower 的 generation=1 样本还可交叉播种。绑定发行者/会话/时序及最新健康状态，停止恢复要求边界之后的新完整读数。
4. **P2 / FR4-04**：清单记录 13 文件，仅比较 9 个，漏四个 processor 统计 safetensors。真实独立重放中把 target12 pre/post action.mean 同时 +100，两个统计 SHA 已变，child 与最终 evaluate-only 仍 exit 0。必须校验完整集合、全部哈希及配置引用的 state_file。只加数值 roundtrip 测试不够。
5. **P2 / FR4-05**：连续 consumer now 可 100.4 回退到 100.1；预排队回复延迟 2 秒后又被打新时间戳并允许 arm。定义所属单调时钟、读期限/请求归属和重连清空契约。
6. **P2 / FR4-06**：`guard_sample` 对非数值目标直接 float 抛错，三次错误后 rejection count 仍 0。统一无副作用解析并纳入结构化拒绝与锁停计数。

每个修复需在实际 wrapper 调用链中注入失败，覆盖作用前/后抛错，不以测试数量代替闭环。原模型/统计没有被监督修改；扰动仅发生在独立副本。

Reviewer 答复：正常 disconnect/connect 各增一次 generation 可以，令牌不可复用比恰好 +1 重要。数据可信度立即锁停、非法目标有限次跳过可作为离线候选；先修复所有异常路径及旧 sample 绕过，现场抱持/去力矩/重力支撑仍需单独决定。

