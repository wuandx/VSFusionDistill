# Core420 纯声呐 YOLOX-S

[同批 1,671 张 Core210/Core420 扩标质检及下游 A 暂停依据](pseudo-audit/README.md)

[按录音类别修复后的 1,654 张下游纯声呐 A](paired-a/README.md)

[2,074 张合并集续训及 Val725 结果](merged-finetune/README.md)

2026-12-05。初始声呐检测器在同一套 Val725 原框上，AP50 比 Core210 高 8.84 个百分点，AP75 高 12.17 点。两组都用同一块 RTX 5060、同一 COCO-S 初始化与三类头起点、seed 0、batch 8、原生 YOLOX 损失和 550 次更新。Core420 比 Core210 多 210 张 agent 复核训练图。[冻结协议](../../../plans/sonar-core420.md) · [Core420 标注](../../../../DataSet/reviews/sonar-human-pseudo-kd/core420/README.md)

| 核心标注 | AP50 | AP75 | mAP@[.5:.95] | 迫击炮 AP50 |
| --- | ---: | ---: | ---: | ---: |
| Core86 | 69.20% | 12.64% | 25.65% | 48.81% |
| Core210 | 83.28% | 26.75% | 36.10% | 79.91% |
| Core420 | **92.12%** | **38.92%** | **47.45%** | **95.25%** |
| Core420 − Core210 | +8.84 点 | +12.17 点 | +11.35 点 | +15.34 点 |

Core420 累计 10 个完整轮次再加 20 步。验收核对 420 张实际训练图、同起点、550 步、末步 checkpoint 与 raw 一致，以及全部 725 个验证 ID。按归档框独立复算 pooled COCOeval。表中是单种子的核心标注初始模型读数，扩标后训练的纯声呐 A 是单独的验证环节。[复算结果](results.json) · [训练证据](evidence/core420/complete.json) · [raw 权重](../../../../ARTIFACTS.md#workflow-local-artifacts) · [逐图预测](evidence/core420/predictions.json)

看板由 Windows 上的既有只读服务提供。训练在 Linux RTX 5060 完成。训练期间在 Linux 记录了 41 条指标，公网服务通过既有计划任务恢复后，已核对训练曲线、550/550 步和末步的三项分数。[训练过程]（历史看板） · [公网验证结果]（历史看板） · [上线核验](../../../../runs/sonar-core420/dashboard-verification.json)
