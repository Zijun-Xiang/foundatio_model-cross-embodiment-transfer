# 公开SO100示范20步：有限独立复核通过

review/public_demo_smoke_review_001.json记录完整边界；主线handoff codex_public_demo_handoff_001.json已冻结（SHA 7ffa0e81cfcfb24b4e16df0c1d215d1804b53c92d47bfd4eb4385c66dcac155b）。564文件含完整checkpoint/optimizer及vendor源码、13数据文件；原目录未改。

训练0/1=454+468=922行，holdout10=364行；只用训练集的mean/std独立重算与保存值精确一致。6视频完整解码，最大PTS对表误差4.45048e-7秒；23个50帧动作块不跨episode。RGB top/wrist对应camera1/2。

新进程先FP32再strict load：500张量key/dtype/value全同；155可训练张量对基线均已变，345冻结张量不变。optimizer155组/465状态张量准确step20，名字顺序、moment shape/dtype及数值全同；BF16禁用scaler、CPU/CUDA RNG也恢复。三次保存噪声评估[0.1464470923,0.6348233819,0.6846824288]与原报告逐项差0。独立复核新增optimizer步数=0，GPU进程已结束。

必须保留FP32-before-strict-load；加载实际optimizer state，不能用config默认lr/betas覆盖。20步约4.12秒只覆盖原训练循环，非端到端耗时；三loss两升一降，不称收敛/任务成功。episode10只在本次训练留出，预训练是否见过未知。这是6维SO100源域诊断，不是12维NexArm迁移或实机部署。远端来源本轮未重查，只核对冻结本地审计/源码/LFS记录与内容。
