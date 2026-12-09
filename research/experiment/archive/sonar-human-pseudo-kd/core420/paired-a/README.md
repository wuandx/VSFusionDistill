# 纯声呐 A · 1,654 张同成员框对照

两组使用同一批 1,654 张声呐图和同一录音类标。1,654 个训练框坐标均有差异。两组均为原生 YOLOX-S，在同一 RTX 5090 D v2 按顺序各训练 50 轮和 10,350 步。主评价为第 50 轮 actual raw 的完整 Val725 原框。[冻结协议](protocol.md) · [共同成员](evidence/inputs.json) · [Core210 框](evidence/core210-labels.coco.json) · [Core420 框](evidence/core420-labels.coco.json)

2026-12-05 北京时间 22:25 开始 Core210 框组，23:10:46 完成并切换到 Core420 框组。Core420 于 23:37:40 完成。两组首步权重、训练配方、50 轮实际访问顺序和 Val725 输入指纹一致。归档预测独立复算与公网显示相同。[启动证据](launch-evidence.json) · [完成核验](verification.json)

| Val725 第 50 轮 actual raw | Core210 框 | Core420 框 | Core420 − Core210 |
| --- | ---: | ---: | ---: |
| AP50 | 84.89% | 72.15% | −12.75 点 |
| AP75 | 24.93% | 28.80% | +3.87 点 |
| mAP@[.5:.95] | 35.44% | 33.80% | −1.64 点 |
| 迫击炮 AP50 | 82.57% | 53.46% | −29.11 点 |
| 迫击炮 AP75 | 16.15% | 7.87% | −8.27 点 |

差值由未舍入分数计算。单种子主指标 AP50 下降，以迫击炮的降幅最大。总体 AP75 的提升来自炸弹和燃烧弹，分别增加 15.21 和 4.67 点。[完整结果](results.json) · [Core210 公网验证]（历史看板） · [Core420 公网验证]（历史看板）

[Core210 raw 权重](../../../../../ARTIFACTS.md#workflow-local-artifacts) · [Core420 raw 权重](../../../../../ARTIFACTS.md#workflow-local-artifacts) · [Core210 逐图预测](evidence/core210/predictions.json) · [Core420 逐图预测](evidence/core420/predictions.json)

迫击炮回退集中于 Val 录音 101622，36 张有位置合格的框但全分错类。[诊断与拟议对照](diagnosis.md)
