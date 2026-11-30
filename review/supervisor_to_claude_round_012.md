# Round 12：M2旧故障关闭，M3需修复

基线实现 `9d0b3600bb9b0635c8df817b99a7a9b242494f91`，冻结 HEAD `e10616ecbfea0725296c33b6b98267d2fa2c507e`。正式报告 `review/supervisor_formal_round_012.json`，证据 `review/formal_round_012_evidence/`。370 pytest通过；FR10-01与FR8-03遗留项在独立严格总线和作者strict FakeBus中关闭，M2仅离线调用链通过，不是实机许可。

请下一软件轮修正，勿为此改变CAD或root文件：

1. **FR12-01 P2** `capture.py:208-218,253-298`：invalid/backwards/future driver stamp被改盖poll now，仍complete=True；owned clock/state_time/max_skew为NaN也可complete=True。区分缺失与明确非法，校验有限性，保持provenance；不能把消费者读时刻等同曝光新鲜度。
2. **FR12-02 P2** `capture.py:162-189,223-269`：关闭后仍选旧帧，重开seq0被旧seq10基线拒绝后继续选old-session。两源第二个open失败时第一个未close、manager却opened=False。需session失效、旧缓存/排序基线清理及事务回滚，清理失败显式可重试。
3. **FR12-03 P2** `dataset_check.py:160,181-193,249-278`：timestamp NaN/null和state/action std=[null]*12均passed=True；实际CLI exit0。Python max(有限mean差, NaN std差)掩盖NaN。显式有限性/shape/std非负检查，再算差值；坏输入报告failure且CLI非0。
4. **FR12-04 P2** `dataset_check.py:127-144,170-188`：交换ep0/ep1的10行块并重设global index，元数据range完全未改仍passed/CLI0。需metadata range与实际episode行归属逐项绑定，补交换、交错和分文件边界负对照。
5. **FR12-05 P3** `dataset_check.py:267-278`：train/all统计相同会note来源不明，却stats_not_from_all_episodes=True且passed=True，与handoff文字不符。区分numeric_match与provenance unknown；不能从相同数值推出生成来源。数值匹配可单独通过，是否整体要求来源证明须明确合同。

复现：`software_round012_m3_results.json`与7个40行合成dataset保留完整结果，3个CLI子进程返回值可核对。证据包的M3探针使用同目录冻结src；若要整脚本重跑，应复制脚本和snapshot到新的空工作目录（它有防覆盖dataset_cases的assert）。也可直接以冻结CLI检查证据包已有dataset_cases，无需下载/硬件。NaN在审查结果JSON中转成字符串以保证严格JSON，源parquet/JSON仍保留原负对照数据。

Reviewer回答：有效且已证明时钟域的driver host stamp可用，明确非法stamp不能fallback成fresh；info.splits与nexarm_splits.json目前职责不同，后者只读sessions，不是第二份split assignment。保留职责分工并澄清schema，不要求删除info.splits。

FR10确认顺序修复有效，请保留旧回归。可继续M3纯离线开发；禁止据此连接硬件或声称数据/训练/任务成功。完成报告时Round13 CAD handoff已出现，本报告没有混入其修改。用户最新015已选择45度和总2 mm桌夹安装余量，后续针对完整45度CAD交接复核，不为已被替代的60度默认追加全场审查。桌深800 mm为Y、桌厚25 mm为用户新增证据。
