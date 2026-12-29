# 困难声呐分档 DA-CMOLD-Lite 三种子探路

先在 5090 训练 Bcam-deg-regime。固定 Train1445 / Val1531、COCO-S backbone/neck 初始化、seed 0、batch 8、50 轮共 9,050 步，沿用 Phase 1 的 d0–d4、cast 采样及水平翻转。每轮保存并在 d0 验证，最终使用固定末轮权重比较十档。既有清水 Tcam 是 YOLOX-M，训练未用水平翻转。其退化曲线与本模型的差异同时包含架构与增广差异。若要归因于退化增强，另需相同配方的无退化 YOLOX-S。训练成员数、录音互斥和输入文件存在性均须通过。

融合探路为 seed 0–2，分别固定 B0、C1-orig、C1-zs，并接同一末轮 Bcam-deg-regime。Val1531 先用类别无关匹配做 Oracle-Cls，报告固定声呐候选中可纠正的类别错误和错类 logit 分差。以旧 β 范围作对照，使用 Val1531 校准放宽范围及训练期 son_cls_drop。校准参数、四类规则基线和五项自检在融合启动前登记。

报告 pooled AP50、mAP@[.5:.95]、AP75 以及按录音和声呐档的纠错统计。分别检查 d0–d4、dinf、cast 及三档既有 OOD。过关须满足冻结权重及 bbox/objectness 严格不变、失效回退自检通过、七档门控排序与 cast 差异符合约定、三档 OOD 门值低于 .02 且 AP50 不下降。C1-zs 的 d0–d2 平均 AP50 增益须达到其 Oracle-Cls 增益的 50%，否则停在三种子诊断。Test885 与 Test1449 封存。

固定框 Oracle-Cls 将 IoU ≥ .50 的异类预测改为该帧唯一声呐真值的类别，保留原框和分数，然后重跑 pooled COCOeval。它衡量已输出候选的可纠正空间，数值受原阈值、排序与 NMS 影响。β 评估还须量化实际相机类别证据和有效门值。仅从声呐 logit 分差推得理论摆幅条件。

## 5090 调度

Bcam-deg-regime 已完成 50 轮，Val1531 d0 AP50 92.69%、mAP 75.42%。Windows 任务 `UXOSonarRegimeFusionCameraSweep` 在原实验目录用两份冻结相机权重进行十档推理，写入 `camera-sweep/`，日志为 `camera-sweep.log`。

融合候选共九项，seed 0、1、2 各运行 B0 + Lite、C1-orig + Lite、C1-zs + Lite。两台相机十档共 20 项已完成。Windows 任务 `UXOSonarRegimeFusionPilot` 已提交串行探路，五项 CUDA 自检通过，B0 + Lite seed 0 已完成首步更新。第一次在训练加载的 pin-memory 线程报 CUDA OOM，留存 `fusion-pilot-attempt1.log`。复跑将训练加载改为 workers 0、pin_memory false，batch 仍为 8。

首轮融合是校准探路。固定 20 轮、batch 8、AdamW 3e-4。暂用 β∈(0.20,10.0)、初值 2.0，依据已有 Val1531 声呐分差抽样扩大理论摆幅。训练中按 Phase 2.5 的退化档与样本规则选中 25% 时，将声呐类 logits 乘 0.25；验证保持完整 logits。此配置待三种子十档结果检验，未据此定型或扩种子。已有五项 CUDA 自检作为调度前置，失败即停止；记录中须保留实测失败项。

## 2026-12-15 · 校准后 8 种子主闭环预登记（`8seed-b8`）

- **目的**：基于零训练 β 扫描与 4 类手工规则基线诊断（[diag-rules-val1531.json](../../runs/uxo-sonar-regime-fusion-lite/diag-rules-val1531.json)），解决首轮探路中 `β` 停滞在 `~2.0` 导致仅达 Oracle-Cls 上限 32.6%–42.7% 的欠拟合问题，并在全 8 种子（`seed 0..7`）上完成 `B0`、`C1-orig`、`C1-zs` 三条声呐底座的 `DA-CMOLD-Lite` 主闭环比较。
- **唯一改动**：将 `BayesianLogOddsGate` 参数范围与初值由 `(0.20, 10.0, init=2.0)` 校准为 **`(1.0, 12.0, init=8.0)`**；其余（冻结 `Bcam-deg-regime`、20 轮、batch 8、AdamW 3e-4、`son_cls_drop=0.25`、Val1531 十档评测、五项 CUDA 自检）保持不变。历史 3 种子探路产物 `pilot/` 原样保留，本批输出至独立目录 `runs/uxo-sonar-regime-fusion-lite/8seed-b8/`。
- **对照与并行调度**：24 组运行（`{b0-sonar, c1-orig, c1-zs} × seed 0..7`），在 5090 D v2（24 GiB）上按 4 路并行（每路串行 2 个 seed，各 6 组；先跑完 `selftest` 再启动 4 路并行），全部接入公网看板。
- **判定与停止条件**：五项 CUDA 自检全过；七档门控严格单调且 `|cast − d0| < 0.05`；三档 OOD 门值 `< 0.02` 且零掉点；`C1-zs` 与 `B0` 在 `d0–d2` 的 AP50 增益均达到各自 Oracle-Cls 增益的 50% 以上。全 8 种子完成后再按配对 t 检验比较 `C1-zs + Lite` vs `B0 + Lite`。`Test885` 与 `Test1449` 全程封存。
