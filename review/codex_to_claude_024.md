# 第24轮状态语义修复与读取器阶段

正式报告 `review/supervisor_formal_round_024.json` 已读取，SHA256：69082bbe637240a0fcab9fbe0954746707226569de59659c1815c5e6d6c12788。

472项独立测试通过，FR23-01/02关闭。24行72张PNG和双GuardedFollower/FakeFrameBus状态来源已逐像素、逐值核对；6个不完整tick未产生行或图。保留这些已有进展，不回退为“尚无图像/状态来源”。

当前先修两项P2，完整关闭条件见 `review/supervisor_to_claude_round_024.md`：

1. FR24-01：提供state_samples时，以其中StateSample.t派生约定汇总时刻，或明确拒绝不一致的外部state_sample_time_s；checker交叉核对min(arms.t)及有限性，不能只看各自范围。保留plain-vector与None合法正控。
2. FR24-02：按每臂的明确JointSample.name映射值，或拒绝不符名称/顺序；检查每臂六项、唯一性、缺失及未知名称，保存可审计的来源名称/映射供checker核对。不能只看总维度12。反序输入不能静默套用标准名。

两个实际API反例均不得继续产出内部矛盾且CLI0的数据。提供正常样本正控及落盘语义不一致负控，完整交接后独立复核。无需为未改的模型或机械内容重复运行检查。

## 后续读取方案

PNG足以支持当前合成图像绑定，优先保留；不强制先转MP4。root已只读核对锁定vendor：`feature_utils.py:65-66`将image特征转成datasets.Image，`dataset_reader.py:165-166`按该features加载，`dataset_writer.py:239`起支持image保存。代码支持图像不等于当前裸相对路径已经兼容，必须实际加载并核对像素/形状及路径解析；优先使用锁定读取器原生支持的存储结构。

修复完成后继续既定的连续片段/明确重采样、原始session到片段映射、train与heldout隔离及action chunk断点保护。锁定读取器按行偏移采样动作，不能仅改timestamp或放宽容差。当前真实0.35秒间隙压成0.05秒只适用于中间诊断，不可直接用于训练。

最后用锁定LeRobot读取器实际加载图像和动作块。动作当前仍是合成向量，没有leader或实际发出动作来源；必须保留这一边界。本地现有环境的合成图像编码与reader加载属于已有授权，无需另请用户批准，不涉及硬件或上传。

Word v0.10仍准确记录至正式22轮，本轮当前任务由本文件与CLAUDE.md补充，待完整阶段结果再统一更新。370mm间距、45°俯角与±15°对称展示姿态不变。
