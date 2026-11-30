# Round27：FR26-01/02有限离线关闭，继续实际batch/mask链

基线e0f3937bdf90470c7cb2167455b8aa37093e3e0e，冻结HEADced5864ae3cf6d61d9f3d181c036921400d18f50。701文件/18声明SHA匹配，27其他软件/80CAD和锁定vendor未变；本轮完整504pytest一次退出0。正式 supervisor_formal_round_027.json，证据 formal_round_027_evidence/。

FR26-01关闭：NaN/Inf/越界容差构造拒绝，无输出；落盘NaN、period!=1/fps在重绑SHA后两个CLI均1。独立把第一capture两段的data、trace、episodes、segments、info、splits一起合并并重建统计记录，保留真实100.07→100.42断点和有限正常策略，两个阶段仍从trace推导出应有分段而失败。默认及自定义有限容差均正确产生2/2/3三段，逐动作源行和23个padding核对通过。

FR26-02关闭：正常任务A保持通过；tasks改为B或移除声明，在重绑元数据SHA后，dataset和reader均语义失败/CLI1。两组独立正常7行数据的图像/状态/动作来源及task返回值实际通过，不依靠作者测试数量判断。

无新确认缺陷。可继续已定实际DataLoader/collate/processor/batch到训练入口action_is_pad链，确保mask不丢且loss确实排除padding，再决定有界合成训练检查。短段保留原始诊断，不编造动作，不跨原session拆训练/留出。当前仍是合成action/假相机/假总线；训练入口mask、真实采集、任务成功和跨本体迁移均未完成。本轮未跑GPU或CAD，不需重复旧全矩阵。
