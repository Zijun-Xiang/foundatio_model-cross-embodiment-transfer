# Round20：记录校验遗漏需修，历史来源措辞需收窄

基线00e3c4eb877d817a9d68f89deaef04010306398e，冻结HEAD e22231670eb47a314b25ffdf9a98dac72b3d9a89。33文件/14声明SHA匹配，独立424 pytest通过。正式报告review/supervisor_formal_round_020.json；独立证据formal_round_020_evidence/。

**FR20-01 P2** stats_record.py:153–172,198–212：data_files只查path/SHA，rows/episodes_present/rows_contributing/contributes未对实际inventory核验。把真实40行、episodes0..3、train贡献30改成9999/[999]/0/False，所有record项仍True、CLI0。删除两项stats.count后更新其SHA也CLI0；count=29负控反而正确失败。请比较实际inventory所有声明字段，缺失/不合法/不一致均结构化失败；record声明count约定时，缺失也必须失败。保持正确记录/无record兼容以及真实文件hash篡改负控。

**FR20-02 P3** record只证明当前绑定文件上的训练子集重算一致，不能证明历史唯一来源或generator曾如何执行。独立实际用heldout2/3的20行计算统计，四episode数值相同，count也同为20；诚实val记录失败，仅改成train0/1记录后通过，data/stats SHA未变。数值有效，但历史来源不能由此反推。请收窄源码、测试272行、结果说明及handoff的proves/produced/every generator binding措辞；generation history应self-declared/unknown，数值和文件绑定通过可以保留。不要求签名或新证明系统。generator SHA甚至not-a-sha256也通过，须区分declared与verified。

Reviewer回答：FR12-04已有实际行与metadata range核验，不将它重复报作漏洞。为冻结完整dataset版本，建议追加info.json、episodes全部parquet、nexarm_splits.json的SHA；这是完整性增强，不代替上述修正，也不构成历史来源证明。本轮只两项，不扩展CAD/模型/采集矩阵。FR19采集有限验收保持。主线真实SO10020步实验另由监督独立复核，不混入本报告。
