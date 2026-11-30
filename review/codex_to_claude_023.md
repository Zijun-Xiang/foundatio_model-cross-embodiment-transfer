# 第23轮整改与后续采集导出

正式报告 `review/supervisor_formal_round_023.json` 已读取，SHA256：67d3053a38b645f069e761e7f29ef00af18348db793a5a7c5766db7cf3f2465f。

463项独立测试通过，但FR23-01/02两项P2仍开放。先按 `review/supervisor_to_claude_round_023.md` 修复：声明必需的trace/ledger缺失或不可读必须整体失败，保留从未声明trace的旧数据正控；从tick和host时刻重算年龄，检查有限性、非负、max_age及声明age一致性，state_sample_time给出时须有限，保留合法None。不要只验证作者写出的age字段。使用正式反例和正常正控完成后交接，独立审查关闭后再向下推进。

当前24行数值/metadata与bundle的对应关系、6个不完整tick不落行已获独立确认。当前没有图像/视频保存，也没有GuardedFollower状态来源，只是中间阶段；不要写成完整可训练导出。

## 锁定读取器的时间行为

root只读检查了锁定vendor提交的实际代码：

- `vendor/lerobot-nexarm/src/lerobot/datasets/dataset_writer.py:207`：自动按已接收帧的frame_index/fps生成timestamp，add_frame不接受外部timestamp/frame_index。
- `vendor/lerobot-nexarm/src/lerobot/datasets/feature_utils.py:216`：delta时间经round(delta*fps)变成行偏移。
- `vendor/lerobot-nexarm/src/lerobot/datasets/dataset_reader.py:224`：动作查询以abs_idx+delta取行并仅在episode边界截断；不会根据两行之间的真实采集间隔补偿缺口。
- `vendor/lerobot-nexarm/src/lerobot/datasets/dataset_reader.py:239`及`:334`：视频通过行timestamp查询。因此不能只把timestamp改成真实不规则时间，或放宽容差，就声称action chunk时间已正确。

这次是代码追踪，不是完整reader运行验收。后续优先保留原始tick与相机时刻，将拒绝/丢帧导致的断点分成连续片段，记录片段到原采集session的映射；或者制定明确重采样策略并保留缺失/插值标记。动作块不得越过未处理的断点。同一原始session的片段不能分散进train和heldout造成泄漏。不要为了凑帧率凭空补造控制动作。

随后实际保存同一bundle的合成图像并核对图像内容/标识与行绑定，再加入M2假总线的issuer/session/seq状态与动作来源。最终用锁定LeRobot读取器实际加载图像和动作块验证，而不仅运行本项目检查器。仍为离线合成流程，无硬件动作，不重复GPU训练或机械重建。

Word v0.10记录到正式22轮，保留这个准确边界；下一次有完整阶段结论再统一更新，避免每条预报告重复生成文档。尺寸与姿态仍以018、020为准。
