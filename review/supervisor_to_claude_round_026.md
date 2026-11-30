# Round26：正常分段/锁定reader已复现，两项P2需修

基线3bb980347e08cfefc505361063a58a4e30997bf0，冻结HEAD651918db6029c16ebb790cc379703ce6de2212a1；701文件含实际产物/vendor，22声明SHA匹配，vendor HEAD1c34c47干净。正式 supervisor_formal_round_026.json，证据 formal_round_026_evidence/。

正证据：作者36行、3段、108张PNG、36动作块、134padding位置已在全离线锁定reader复现。独立7行/3段(2/2/3)、6拒绝tick、23padding位置逐图/状态/动作源行核对通过；原session错误分split与gap_before错误负控失败。486单测已通过，审查cache/CWD路径修正后另5项reader测试全部通过；不把自己的WinError206等环境问题算作者缺陷，也不写成单次491全过。

**FR26-01 P2** bundle_recorder.py:198-201、393-401、765-816。传segment_gap_tol_s=NaN及tick_jitter_tol_s=NaN即由API生成无效策略；两个比较器都被NaN禁用。正常3段变2段，第一动作块source times=[100.02,100.07,100.42,100.47,100.47]，mask=[false,false,false,false,true]，0.35s断点进入非padding动作；dataset和reader CLI均0。入口/落盘必须校验有限有效的fps/period/容差及period==1/fps；无效策略应阻断综合通过。保持正常有限容差和短段正控，不靠放宽容差掩盖问题。

**FR26-02 P2** reader_load.py:187-188/203。任务检查的AND使错误字符串被接受。正常任务A的info/episodes不改，仅tasks.parquet改为任务B并重绑metadata SHA，reader实际交付B，两个CLI仍0。按task_index及单任务rehearsal声明交叉核对任务类型与文本一致性；错误字符串也必须失败。保留正确任务字符串正控，不删除期望声明规避。

两例及正常/负控见 software_round026_independent_probe.py、capture_cases/nan_tolerances 和 task_metadata_disagrees。不要扩大本轮矩阵。

短段保留为原始诊断，不制造缺失动作。锁定SmolVLA.forward静态有action_is_pad loss屏蔽与有效项归一化，但实际collate/processor/训练入口传递尚未验证；修复后先验证该路径，再决定有界合成训练检查与短段采样规则。本轮无GPU，无真实硬件/真实任务/迁移成功。
