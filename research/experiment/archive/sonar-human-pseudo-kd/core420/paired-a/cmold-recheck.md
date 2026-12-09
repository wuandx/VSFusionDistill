# CMOLD 发表版与 1,654 张同成员 A 的差异

2026-12-06。依据 IEEE Access 发表版 PDF 的 §III-A、§III-B、§IV-A/B 和 Table 2/3。工作区保留原文 PDF 与逐行提取，CMOLD 作者 LaTeX 在本地尚无。论文 DOI 为 10.1109/ACCESS.2026.3666096。[发表版 PDF](../../../../../ARTIFACTS.md#workflow-local-artifacts) · [作者机构出版记录](https://research.itu.edu.tr/en/publications/cross-modality-object-level-knowledge-distillation-for-enhanced-u/)

## 标注与训练

| 项目 | CMOLD 原文 | 这轮 Core210/Core420 的 A |
| --- | --- | --- |
| 核心标注及扩标起点 | §III-A(1–3) 选具代表性的核心图，覆盖目标、尺度、回波强弱与位置。加增广训练初始声呐检测器，精度稳定后再扩标 | Core420 已按录音、类别和弱回波等因素覆盖，Core210/Core420 使用 YOLOX-S、固定 550 步和无增广。固定步数是本地对照设计 |
| 伪标签筛选 | §III-A(3–4) 按置信度筛选，合并或删除重叠、冲突框，随机人工抽检 | 两组候选按录音类别及共同分数线 0.15 选首框，风险图单独盲审。阈值、录音类标规则和训练成员交集均是本地设计 |
| 合并与微调 | §III-A(4–5) 把核心标注与合格伪标签合并，并继续微调初始声呐模型 | 这轮 A 固定共同的 1,654 张伪框训练图，从同一 COCO-S 初始化独立训练，核心图未参与 A。Core86 的旧合并实验单独登记 |
| 输入和预算 | §III-B、图 5/8 说明声呐极坐标表示和保留两种传感器坐标域。Table 2 报告 200 轮与 batch 8 | 当前 A 采用原生矩形输入，各 50 轮、10,350 步。此前已有别的训练成员和起点下的 polar2 复现 |

[§III-A 原文提取](../../../../../ARTIFACTS.md#workflow-local-artifacts) · [§III-B 原文提取](../../../../../ARTIFACTS.md#workflow-local-artifacts) · [Table 2 原图](../../../../../ARTIFACTS.md#workflow-local-artifacts) · [本轮协议](protocol.md) · [旧 Core86 合并集与微调](../../../cmold-2077-paper-alignment/README.md)

论文未披露核心实际张数、扩标准入阈值、初始扩标器规格、增广配方、抽检量或 Table 3/5 纯声呐行的具体初始 checkpoint。表 2 的 200 轮属于公开实验配置，无法据此确定初始扩标器和合并微调各自的训练长度。近 4,700 对是训练和验证合计，具体录音划分未知。§IV-B 的 YOLOX-M 是同模态声呐 KD 对照的教师。论文也报告纯声呐的迫击炮检测相对较弱，具体错类途径仍需依据我方候选复算。[§IV 与同模态对照](../../../../../ARTIFACTS.md#workflow-local-artifacts) · [本轮候选诊断](diagnosis.md)

## 对下一项对照的影响

若优先补齐论文的数据流程，先测 Core420 框组加回同一套 420 张复核核心的效果。已核对核心与 1,654 张交集完全互斥，合并为 2,074 张。用现有 Core420 A 作对照，固定同一起点、10,350 步、原生 YOLOX 损失和 Val725，唯一干预是加入 420 张核心图。之后可单独测从初始扩标器接续微调和初始阶段增广。仅换回 408 个迫击炮框适合回答另一项因果问题，即迫击炮框来源对现有 1,654 张对照的影响。[Core420 复核标注](../../../../../DataSet/reviews/sonar-human-pseudo-kd/core420/README.md)
