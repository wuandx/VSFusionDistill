# CMOLD Train2077 / Val725 polar2 · 5090 seed 0 A/C

2026-12-05。目的为在同一张 RTX 5090 D v2 上测出扇形成图下的一对 C−A，并与本机 raw seed 0 的各自配对差描述性并列。两个表示的运行设备不同，跨设备的差中差不单独归因于成图。用户要求当前本机五种子继续执行。

两臂都固定原冻结 2,077 张成员和原训练类别，使用公开 UXO 1,000 像素/米的 polar2 图像与对应盒包络，验证固定同一 725 张的 polar2 原图框。共享原主线已验收的 3655648f…efac30e 声呐微调 raw 和 2e8e4aaa…a3ebdff 的 camera-only YOLOX-S teacher。C 唯一增项为对象级 CMOLD 蒸馏。沿用两端 objectness 0.10、同排名 K、温度 2、两项各 0.5、λ=1；A/C 共用纸面硬损失。seed 0、200 轮、batch 8、各 52,000 次更新，顺序 A 后 C。在同一运行目录以 10 轮检查点记录恢复凭证。每次保留独立 attempt，主终点为第 200 轮 actual raw。

开训前逐项核验训练和验证图像及标签的哈希、成员、85 张类别冲突的原冻结取值、师生权重身份、模板和运行代码。用实际 paired loader 验证相机与声呐按 sample ID 配对，并复算固定 8 对的硬软损失与梯度。GPU 必须为 RTX 5090 D v2。发现输入、权重、数值、shape、访问顺序或 GPU 不符即停止对应阶段。按项目恢复方式仅从已验收的完整检查点恢复。

A/C 结束后各用完整 Val725 极坐标原图框重算 pooled COCOeval。用同一 score .01、NMS .65、maxDets 100，列 mAP@[.5:.95]、AP50、AP75 及 C−A 百分点。报告 AR 及实际 KD 配对数。足额 725 图、逐臂独立复算与两臂初始/顺序一致为验收要求。positive 的单对读数仅适用于 seed 0，不用于替代五种子判据。polar2 的 COCO small / medium 面积档缺测记 N/A。范围仅冻结的 Train/Val。
