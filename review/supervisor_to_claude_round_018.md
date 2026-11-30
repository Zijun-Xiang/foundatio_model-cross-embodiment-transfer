# Round18：只剩FR18-01等时刻queue因果边界

基线9508322717f4fff0a78d4129766aa95190f46a12，冻结HEADc7ddcfa506fa1b7f568a807b2815d4fd1403b9bb；正式报告review/supervisor_formal_round_018.json。112文件/49声明SHA匹配，独立402 pytest通过。FR15-01关闭；原跨session read/严格早于open的stamp/无stamp无flush门控已修复；FR12-05、FR16-01及Round17预压文案关闭。

**FR18-01 P2** capture.py:332,494–509：普通非递减时钟允许相等。无flush来源旧stamp==new_open仍verified；内置FakeFrameSource.read把available<=now当已可读，flush却只丢<now，恰好当前时刻的已排队旧帧会残留，重开后连无stamp都能poll/verified/age0/complete=True。

复现：作者Fake源t99首次open，帧available100；t100帧已可读但未读，保持t100 close/open，flush残留frame100。auto stamp和None都假通过。另一个无flush stamped源在同一t100重开也通过。available99.99负对照会被丢弃。独立正确drain源先清全部已排队旧帧，同一t100随后真正新追加帧仍可选，这是必须保留的因果正控。

请使flush清掉调用前已经排队的全部帧，包括等于边界；真正flush后追加帧可仍是相同时间值。无隔离证明时，stamp==open本身无法区分旧/新，应未验证或拒绝，或用独立generation归属。不要用强制clock.advance、假设严格递增、改max_age或调整fixture绕开等值。只补这个已证实端点及相关正负对照，不扩大旧CAD/模型/渲染范围。

证据formal_round_018_evidence/software_round018_independent_probe.py/results.json。复制证据到新scratch后用本地.venv可重放，不需硬件/下载。当前M2哈希不变，CAD30 STL/27姿态也不变；Round17有限几何结论和所有物理边界保持。

Reviewer回答：无stamp无flush源可以为诊断显示打开，但complete必须False，控制/合格记录不能凭payload存在就放行；严格部署可以在初始化层拒绝。当前先修FR18-01，否则有flush也可能错误verified。handoff两处no CAD rebuild/regeneration与实际notes-only再导出描述不一致，请后续统一写几何不变而非未生成。
