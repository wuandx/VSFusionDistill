# UXO 声呐分档划分上的前提验证与跨模态蒸馏预登记（`uxo-sonar-regime-shift`）

- **立项日期**：2026-12-12
- **状态**：阶段 0 已启动（2026-12-12）。本文件在训练开始前冻结；执行中的修订记在文末「执行前修订」。
- **输出根目录**：`runs/uxo-sonar-regime-shift/`
- **数据平台**：[声呐分档候选划分](../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212/README.md)，Train 1,445 对（17 条有效录音）/ Val 1,531 对（19 录音）/ Test 1,449 对（20 录音）
- **分档依据**：[uxo-sonar-regime-split](../archive/uxo-sonar-regime-split/README.md)
- **硬件与复现环境**：本机单卡 `RTX 5060 Ti 16GB`（PyTorch 2.7.1+cu128，FP32，seed 0），全臂同卡同初始化；原研究目录 `/mnt/d/agent_workspace/水下/声呐目标检测` 保持只读。

## 1. 目的

方向一的前提是「存在一个纯声呐会识别错、而相机仍然可用的数据集」。在既有 6:2:2 上这个前提不成立：纯声呐 `B0` 的 Val885 AP50 为 97.06，且把全部错类改成正确只带来 +0.17 mAP，没有可蒸馏的识别错误。

声呐分档划分把每类里 train 没见过的声呐档（多径条纹、灰雾、栅栏条纹、重条纹、海底椭圆、飞越）挪进 val/test，Train 见过的那一档只占 Val 402/1,531（26.3%）、Test 297/1,449（20.5%）。本计划验证这个前提是否成立，成立才谈蒸馏。

1. **阶段 0**：纯声呐在新划分 val 上是否真的掉分并产生可计数的错类，同时相机是否仍然可用。
2. **阶段 1**（仅当阶段 0 通过）：同一划分、同一配方下，跨模态特权蒸馏能否减少声呐错类。
3. **阶段 2**（仅当阶段 1 有提升）：推理期接入相机（特征层融合）能否进一步提升。

## 2. 唯一改动

| 阶段 | 唯一改动 | 相对谁 |
|---|---|---|
| 0 | 数据划分 6:2:2 → 声呐分档候选版 | 既有 6:2:2 读数只作量级参考，**不可直接相减** |
| 1 | 在阶段 0 的声呐学生上增加既有 CMOLD 的类别 + objectness 响应 KD 项 | 阶段 0 同种子 `B0` |
| 2 | 推理期增加相机输入与门控 | 阶段 1 同一学生 |

模型结构、COCO-S 初始化、640×640 等比右下补 114、BGR 0–255、SGD（`lr=0.00125 → 0.0000625` 余弦，momentum 0.9，Nesterov，wd 5e-4，norm/bias 不衰减，grad clip 35）、batch 8、50 轮、固定末轮 `actual raw` 评测，全部沿用 [da-cmold-phase1.md](da-cmold-phase1.md) 的 `B0` 配方。KD 参数沿用 [cmold-single-loss/factorial/protocol.md](../archive/cmold-single-loss/factorial/protocol.md) 的固定值（温度 2、KD 双项各 0.5、整体 λ=1、候选阈值 0.10）。

**禁止复用任何 6:2:2 权重作初始化**（`Bcam-M 4754fc17…`、`Bcam-deg 8ed6f7c3…`、既有 `B0` 等）。它们在 6:2:2 Train2655 上训练，已见过本划分 val/test 的全部录音。只能从 `runs/recording-repartition-5890/assets/yolox_s_coco.pth` 加载 `backbone.` 与 `neck.`，3 类 `YOLOXHead` 随机初始化。

## 3. 实验臂

| 臂 | 目录 | 内容 |
|---|---|---|
| `B0` | `runs/uxo-sonar-regime-shift/b0-sonar/` | 纯声呐 YOLOX-S + `SonarMirror` p=0.5，新 train 1,445 对，50 轮（≈9,050 步），seed 0 |
| `B0-stepmatched` | `…/b0-stepmatched/` | 同 `B0`，但训 16,600 步，与 6:2:2 `B0` 同步数 |
| `Tcam` | `…/tcam/` | 清水相机 YOLOX-M，新 train 1,445 对，50 轮，seed 0，**不做退化增强** |
| `C1` | `…/c1-kd/` | 阶段 1：`B0` 配方 + `Tcam` 特权蒸馏，训练时读 RGB，部署只输入声呐 |
| `F1` | `…/f1-fusion/` | 阶段 2：`C1` 主干 + 推理期相机门控 |

`B0-stepmatched` 是归因对照：把「训练对数变少」和「声呐档没见过」分开。6:2:2 `B0` 是 2,655 对 × 50 轮 = 16,600 步；新 train 只有 1,445 对，同样 50 轮只有 ≈9,050 步。不同步数时掉分无法归因。

## 4. 前置闸门（正式训练前必过）

1. 录音级互斥复核：train 的 17 条有效录音与 val/test 的 39 条无交集（构建时已核验，正式训练前重跑并留证）。
2. `Tcam` 只访问新 train 的相机图与原相机框；val/test 的相机图只用于评价。
3. 全部臂从同一 COCO-S 预训练起点建，不加载任何 6:2:2 权重。
4. 真实数据前反向冒烟：损失有限、KD 项梯度非零、无 NaN。
5. 仅阶段 2 需要：`camera_valid=False` 或全零输入时，融合输出与纯声呐分支最大绝对误差 `< 1e-6`。

## 5. 评测口径

**只评 val（1,531 对）。本划分的 test 在协议冻结前不得读取**，也不适用 [cmold-2077-test885-score.md](cmold-2077-test885-score.md) 的记分规则——那个规则记的是 `Test885`，不是这一套。

- pooled COCOeval：AP50、AP75、mAP@[.5:.95]，score≥0.01、maxDets=100、NMS 0.65。
- 固定操作点 score≥0.25、本端 IoU≥0.50：R50（任一同类命中）、错类数、漏检数、未匹配误检数，逐类列。
- 逐录音均值与 pooled 分开报；单种子与多种子分开报；seed 0 过闸门后才补 seed 1、2。
- 相机与声呐各评本模态 GT，**两者的 AP50 不能直接相减**，只作强弱指示。

## 6. 判定标准

**G0（阶段 0 闸门）——三条全过才进阶段 1：**

- **G0-a**：`B0` 在新 val 的 AP50 ≤ 92%（6:2:2 为 97.06）。
- **G0-b**：固定操作点下 `B0` 的错类帧 ≥ 15（6:2:2 上把全部错类改对只 +0.17 mAP，等于没有错类）。
- **G0-c**：`Tcam` 在新 val 清水档的 AP50 ≥ 95%，且高于同 val 上 `B0` 的 AP50。

**阶段 1 主判据：** `C1 − B0` 的 val AP50 与错类数，seed 0/1/2 各报，并按验证录音成簇做 2,000 次配对重采样给 95% 区间。区间下限 > 0 才记为有提升。

**阶段 2 判据：** 在阶段 1 有提升的前提下，`F1 − C1` 同口径，区间下限 > 0 才记为有提升。

## 7. 停止条件

- G0 任一条不过 → 停。报告「声呐分档划分没能造出可计数的识别错误」，方向一前提不成立，不进阶段 1。
- `B0` 与 `B0-stepmatched` 的 AP50 差 < 1 点 → 掉分来自训练量而非声呐档，结论按「数据量效应」报告，不按「域外档」报告。
- 阶段 1 三种子区间含 0 → 停，不进阶段 2。
- 录音泄漏、初始化/采样/更新数不一致、KD 无有效梯度 → 暂停该对并诊断。
- 任何阶段都不读 test。

## 8. 不可比边界

- 本计划全部读数与 6:2:2 的既有读数（`B0 63.53/97.06/76.04`、`Val885` 七档、`Bcam-deg` 等）**不可比**，不能拼接成一次实验。
- 本划分的 val（1,531）与 6:2:2 的 `Val885`、label-budget 线的 `Val725` 是三套不同集合，互不通用。
- 声呐档是目视分档，不是聚类输出；`103407` 为边界录音。

## 9. 成本

- `B0` ≈9,050 步；`B0-stepmatched` 16,600 步；`Tcam` ≈9,050 步（YOLOX-M）。
- 阶段 1 每种子一个学生，共 3 种子。
- 阶段 0 全臂同卡串行，未启动前不占卡。

## 10. 执行前修订（2026-12-12，训练启动前）

第 2 节写「全部臂用 COCO-S 初始化」，但第 3 节的 `Tcam` 是 YOLOX-M，两者不能同时成立。启动前按下列修订执行，正文其余部分不变。

1. **`Tcam` 的结构与起点。** 用 YOLOX-M（`deepen_factor=0.67`、`widen_factor=0.75`、`YOLOXPAFPN in_channels=[192,384,768]`、`out_channels=192`、`num_csp_blocks=2`、`YOLOXHead feat_channels=192`，25,281,912 参数），backbone/neck 从 `runs/recording-repartition-5890/assets/yolox_m_coco_backbone_neck.pth` 加载。这与 6:2:2 的相机教师 `Bcam-M` 同构，便于判断「相机教师在新划分上是否仍然强」。`B0` 与 `B0-stepmatched` 仍用 YOLOX-S + `yolox_s_coco.pth`。
2. **`Tcam` 不做水平翻转。** 6:2:2 相机教师的 `resolved_config.py` 记 `augmentation=False`，因此 `Tcam` 也不翻转；`B0` 与 `B0-stepmatched` 保留 `SonarMirror` p=0.5。
3. **步数按实际落定。** Train 1,445 对、batch 8，每轮 181 步。`B0` 与 `Tcam` 为 50 轮 = 9,050 步；`B0-stepmatched` 为 16,600 步，在第 92 轮中途停到恰好 16,600 次更新，余弦日程按 16,600 步计。
4. **test 清单不打开。** 新划分的 `test.txt` 与来源版的 `sonar_test_coco.json` / `camera_test_coco.json` 在训练、评测与前置闸门中均不读取；录音级互斥改用 `recordings.csv` 的 `role` 列核对。
5. **「错类帧」的定义。** G0-b 用本项目阶段 1 既有口径：每帧最高分框 `score ≥ 0.25` 且类别与真值不同，不设 IoU 门。同时另报 `wrong_top1_iou50`（最高分框与真值 IoU ≥ 0.50 但类别错），供判断错误是否发生在已定位的目标上。

## 11. 前置闸门结果（2026-12-12）

`runs/uxo-sonar-regime-shift/preflight.json`，全部通过：

- 样本级：train 1,445 与 val 1,531 重叠 0。
- 录音级：train 17 / val 19 / test 20 三者两两无交集，且与 `recordings.csv` 的 role 列一致。
- 读取范围：仅来源版 `sonar|camera` 的 `train|val` COCO，两个 test 文件均未打开。
- 真实批次前反向：YOLOX-S 损失 111.72、YOLOX-M 损失 86.25，均有限；可训练参数中 230/240 与 302/312 个梯度非零。
- 起点 SHA-256：`yolox_s_coco.pth` = `4592a793…`（与 openmmlab 文件名后缀一致）、`yolox_m_coco_backbone_neck.pth` = `eaab1cad…`；未加载任何 6:2:2 权重。

运行入口：[run_uxo_sonar_regime_shift.py](../../tools/baselines/run_uxo_sonar_regime_shift.py)

## 12. 更正：第 7 节第二条停止条件的推断写反了（2026-12-12，阶段 0 完成后）

第 7 节原文写「`B0` 与 `B0-stepmatched` 的 AP50 差 < 1 点 → 掉分来自训练量而非声呐档，结论按「数据量效应」报告，不按「域外档」报告」。**这个推断方向错了。**

- 差 < 1 点意味着多训 7,550 步也补不回来，因此**训练步数不是掉分的原因**。
- 差 ≥ 1 点才说明步数可能是部分原因，需要按数据量效应报告。

更正后的判定（阶段 0 实测 AP50 差 0.66 点，按此执行）：步数解释不了掉分，`B0-stepmatched` 不构成「域外档」归因的反驳证据。

**但这条对照本身有缺口，需在后续报告里一直带着：** `B0-stepmatched` 只把更新步数对齐到 6:2:2 的 16,600 步，训练对数仍是 1,445 对（6:2:2 是 2,655 对）。因此它只能排除步数，不能排除训练对数变少。阶段 0 之所以仍能支持前提，靠的是同一模型在同一 val 集内的分档对比（见过档 98.92% / 没见过档 25.33%），该对比不依赖跨实验比较。若后续要把掉分定量归给「声呐档」，需要另设一个控住训练对数的对照，本次未做。

原表述保留在上文第 7 节，不静默改写。
