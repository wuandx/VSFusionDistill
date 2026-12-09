# 纯声呐 YOLOX-S Core420

2026-12-05。检验 Core210 再补 210 张 agent 复核图是否提高初始声呐检测器的 AP50。Core420 的三类各 140 张，保留 Core210 的每条图像与标注。新增标注及保旧框的记录见 [Core420 数据说明](../../DataSet/reviews/sonar-human-pseudo-kd/core420/README.md)。

唯一实验干预为新增训练图。直接使用 [Core210 的同卡运行](../archive/sonar-human-pseudo-kd/core210/README.md) 作对照。两组均在同一 RTX 5060 上用相同的 YOLOX-S、COCO-S backbone/neck 和三类头起点、seed 0、batch 8、640 原生矩形输入、原 YOLOX 损失、无增广及相同 SGD 日程。预算固定 550 步。Core420 每个完整 epoch 为 53 步，末轮只做 20 步。训练与读数接入现有只读看板。

主指标为第 550 步 actual raw 在完整 Val725 原框上的 pooled COCOeval AP50，比较与 Core210 的百分点差，附 AP75、mAP@[.5:.95] 与逐类 AP50。Val725 原框 SHA256 固定为 `9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7`。验收核对训练成员和标签、实际访问的 420 张训练图、同起点、550 步、checkpoint 与 raw 一致性、预测覆盖的 725 个 ID 和归档预测复算。若出现身份、预算、覆盖或有限值校验失败，保留失败记录。达成这些条件并确认公网看板展示末步验证结果后停止。
