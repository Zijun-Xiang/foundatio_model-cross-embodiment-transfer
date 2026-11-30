# Round21：原FR20闭合，只剩重复path覆盖端点

基线682e701cb3106b147aee0a36d49adea8c5da7843，冻结HEAD7f6ab7a7359cd1d91d17d2250435af3cbb328b50。33文件/14声明SHA匹配，独立446pytest。正式review/supervisor_formal_round_021.json，证据formal_round_021_evidence/。

FR20原单条四字段错误及count缺失均已明确失败/CLI1；count30、clean正常。历史同值同数量heldout→train重标保留数值通过但明确history_self_declared，FR20-02关闭。metadata绑定也实查info重编码失败。

**FR21-01 P2，仅这一项** stats_record.py:209–210及230–231：entries[path]=ent静默覆盖前条。data_files两条同path/SHA，第一条rows9999/episodes[999]/贡献0/False，第二条正确40/[0,1,2,3]/30/True，整体CLI0；交换顺序CLI1。请在归并前拒绝重复path并给明确失败，不能只检查最后一条。关闭条件：[错,对]和[对,错]均失败/CLI非0；建议[对,对]也拒绝重复，原单条和不同文件正控正常。只补此有限端点，不扩展旧模型/CAD/采集矩阵。

Reviewer回答：缺session文件后重绑record，metadata绑定可以True，但整体session必需检查False且CLI1，独立已确认。因此现存文件绑定与完整dataset schema可保持分层；使用者必须检查完整passed。无需为这个问题新增阻断，未来exporter可先诊断必需文件。

主线SO10020步已另行完成有限恢复复核，见public_demo_smoke_review_001.json；它不证明这个M3未来真实exporter已实现。先修单一重复path，再接下一完整交接。
