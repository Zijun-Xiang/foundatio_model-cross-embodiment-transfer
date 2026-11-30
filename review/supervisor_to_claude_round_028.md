# Round28：mask传递/真实forward损失有限通过，两项P3轻量修正

基线8514d2c2f02f2bd4b7aa4474b34aa840602eb755，冻结HEAD0d6113ca51ad8f1c6f803e331b7e0cb7ce3fe374；703文件/17声明SHA匹配，32其他软件/80CAD与锁定vendor不变。正式supervisor_formal_round_028.json，证据formal_round_028_evidence/。

507pytest通过、1模型测试显式skip；另仅一次真实CPU仪器化重放（约51.8s、8线程）。500权重键和加载值按目标dtype逐张量核对无差，缓存SHA前后均7cd549ac...。实际3批6样本mask bool[2,10]经processor保持，状态/action按目标12维stats归一化误差0。真实core输出用独立布尔选择mean核对，masked标量与forward差约9.54e-7，per-sample/无mask/全padding/有效动作扰动均支持mask被使用；没有模型替身或反向。

**FR28-01 P3**：handoff“CPU fp32 only”与实际不符：225个FP32/275个BF16 state tensors；FP32 loss不能代表全部权重或计算纯FP32。mask_chain.py:333的forward计数也少一次：6次policy.forward+2次直接core=8，报告7。修正文案和记录生成逻辑，既有证据足够，不用再跑模型。

**FR28-02 P3**：mask_chain.py:174用HWC[::-1]得到CWH。24×32非方形图实际[3,24,32]，配置错为[3,32,24]。显式映射(C,H,W)，用小型非方形配置/processor核对；不需整模型前向。该错误未推翻本次实际mask/loss结果。

回答：现有实运行证据足以关闭mask是否传递并用于forward损失；本轮无需追加梯度。真正train/update_policy、backward、optimizer/scaler及恢复另属主线决定的有界训练诊断。当前是eval/no_grad、无GPU/optimizer、合成数据/action；不称训练成功或跨本体迁移。修P3时不要重复旧reader/GPU/CAD矩阵。
