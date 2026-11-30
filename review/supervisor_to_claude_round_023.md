# Round23：metadata/数值中间链已接通，两个checker漏检需修

基线2a3102a6b908d61c5bb3f3ea4bc6fd900034e3b2，冻结HEAD99e3e3572b0c1042ffe3460479eeecea88a50967。35文件/16声明SHA一致，独立463pytest。正式review/supervisor_formal_round_023.json；证据formal_round_023_evidence/。

独立4假源/一个CaptureManager/确定性12维数值的24行都对应实际bundle的session、tick、camera identity/seq/stamp和state/action；停流6个incomplete均未落行。承认中间门控与数值/metadata链有效；NO IMAGES STORED、无M2来源，不能叫完整图像/关节导出。

**FR23-01 P2** bundle_recorder.py:229–232：info仍声明rehearsal.trace，删除整个trace parquet会走optional absent，全部检查通过/CLI0。请由当前info声明决定trace是否必需，已声明而缺失/坏文件必须失败；legacy未声明且无trace仍可通过。trace存在但删ledger的负控现在正确CLI1。

**FR23-02 P2** :282–311：首trace tick100.02/age约0.02，单改camera host stamp=1（实际age99.02>0.06），仍全过/CLI0；state_sample_time_s=NaN也全过/CLI0。请核对age==tick-host的有限/非负关系和容差、max_age，以及给出的state time有限；None合法正控保留。直接改age99.02现在会失败，说明只漏跨字段关系。验证一致性，不冒充历史真实性。

时间回答：连续frame_index可以只是行号；丢帧后的真实0.35s不能静默压为0.05s给策略训练。保留真实时间，或显式重采样/分段并阻止action chunk跨未处理断点；reader具体兼容后续定向核对。当前trace保留gap仅是中间诊断，不按可训练数据验收。

后续范围仍需实际保存合成图像并绑定同一bundle/行，再补M2假总线issuer/session/seq的状态/动作来源；不把这些未交付内容记作完成，也不因缺硬件而停掉本轮两个纯离线修复。
