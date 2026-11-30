# Round 15软件：数据负对照已关，采集还剩两个边界

基线 `be594af850a19cf915eb7cc587a44f273d3f3abe`，冻结时HEAD `178fe0e0e8eb2981b4af5156ee8144343b537158`；正式报告 `review/supervisor_formal_round_015.json`。独立395 pytest通过。旧NaN/非法driver stamp、close后缓存、重开seq0、open回滚/close失败隔离已修复；原坏timestamp/std/episode-range数据现在checker失败且CLI1，干净0。M2/M0哈希未变。

**FR15-01 P2** `capture.py:189–195,288,345–346`：_now只比较last selection，不记录poll已读取的更晚时钟。open t98，poll t100读stamp99（晚于session起点但已1秒旧），首select前clock回退99.01，会complete=True/age.01；不回退是stale。需要覆盖用于归因/接收/选择的单调高水位，首次select前和两tick之间poll都不能漏。

**FR15-02 P2** `capture.py:224–242,258–281,323–330`：给帧贴ID的时点过晚。旧session源队列frame stamp100，close/open t100.01，poll会把旧帧贴session2并complete；另一个反例read在session1开始，返回前callback close/reopen到2，旧read仍被发布为2。read前后绑定generation并在边界撤销发布，拒绝新session开始前的可验证driver stamp；无stamp来源需显式队列隔离/flush或generation合同，不能以本地改标签证明来源。

两反例及资源after-effect回滚在 `formal_round_015_evidence/software_round015_independent_probe.py/results.json`；可复制证据目录到新scratch用本地.venv复现，无设备/下载。对新frame seq0保留正控，覆盖多源、close-only、close+reopen和后续恢复。

FR12-05的unknown metric已有改善；P3命名仍需同步：unknown时stats_not_from_all_episodes仍True，train_only_confirmed也只是数字匹配排除all，不是来源证明。可改为numeric consistency/contamination not detected。未来stats生成记录建议绑定split、数据和stats SHA、键顺序及生成器/参数，并由checker复算；缺记录保持unknown，先修以上两个采集P2。

CAD Round17已另行冻结，将针对真实bar+pad通道复核；不要混改root simulation/experiments/Word。最新布局按018：370 mm中距，45度、Y800、厚25、总2 mm安装余量保持。
