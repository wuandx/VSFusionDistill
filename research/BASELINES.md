# 模型 baseline 结果

## UXO 声呐外观域划分（`Train1445 / Val1531 / Test1449`，2026-12-29）

录音级互斥划分 `recording-pairs-sonar-regime-20261212`（17/19/20 条录音，未见外观域占 `Val1531` 73.7%、`Test1449` 79.5%，`clean-13` 为隔离旧 `Train2655` 的 13 条测试录音 / 885 对）。下表主结果为原双因子 `DA-BLOG`（$g_{\text{vis}}\cdot g_{\text{conf}}$，52,898 可训参数，固定末轮 `actual raw`，单位 %）；注：`B0` 纯声呐训于 RTX 5060 Ti，`GenericAug / B0-SonarAug` 与全部 `DA-BLOG` 融合均训于 RTX 5090 D v2，不同划分成绩不可跨表相减。

| 组别 / 模型 | 种子数 | `Val1531 dinf`（纯声呐）`AP50 / mAP` | `Val1531 d0` `AP50 / mAP` | `Test1449 d0`（一次盲测）`AP50 / mAP` | `clean-13 d0` `AP50 / mAP` | OOD 3 档门值范围 | 证据 |
|---|---:|---|---|---|---|---|---|
| `B0`（无增强）+ `DA-BLOG` | 8（0–7） | 46.22 / 28.37 | 63.67 / 36.09（`+17.45`, 8/8） | 39.01 / 19.21（vs `dinf 32.87` `+6.14`） | 42.73 / 22.05（vs `33.60` `+9.13`, 8/8） | `0.0000–0.0043` | [8 种子汇总](runs/uxo-sonar-regime-fusion-lite/8seed-b8/test1449_summary.json) |
| `C1-zs`（Z-Score 离线 KD）+ `DA-BLOG` | 8（0–7） | 48.20 / 29.93 | 61.24 / 35.63（`+13.04`, 8/8） | 39.49 / 19.50（vs `dinf 35.06` `+4.44`） | 41.87 / 21.67（vs `34.40` `+7.47`, 7/8） | `0.0000–0.0043` | [8 种子汇总](runs/uxo-sonar-regime-fusion-lite/8seed-b8/test1449_summary.json) |
| `GenericAug`（普通增强）+ `DA-BLOG` | 3（0–2） | 70.15 / 40.49 | 84.19 / 46.11（`+14.03`, 3/3） | 未测 | 未测 | `0.0000–0.0045` | [Wave 7 GenericAug](runs/uxo-sonar-regime-fusion-lite/wave7-generic-aug-lite/val1531_3seed_summary.json) |
| `B0-SonarAug`（强基线）+ `DA-BLOG` | 8（0–7） | 76.22 / 44.41 | 86.17 / 47.26（`+9.95`, 8/8） | 70.71 / 33.89（vs `dinf 65.67` `+5.04`, 8/8） | 71.10 / 33.30（vs `64.89` `+6.21`, 8/8） | `0.0000–0.0056` | [Val 汇总](runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/val1531_8seed_summary.json) · [Test 汇总](runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/test1449_8seed_summary.json) |

### Wave 9 离线蒸馏 A–E 归因对照（`UXO Val1531`，`SonarAug`，8 种子，零 `Test1449` 接触）

| 臂（8 种子 `0–7`） | `Val1531 mAP@[.5:.95]`（主指标） | `AP50` | `AP75` | 相对参照关键结论 | 证据 |
|---|---:|---:|---:|---|---|
| **A**（纯声呐 `B0-SonarAug`） | 44.41±2.27 | 76.22±3.52 | 48.74±2.90 | 强底座基线 | [归因报告](runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/wave9_ae_val1531_report.md) |
| **B**（仅 `objectness` KD） | 44.56±1.58 | 75.48±3.25 | 49.15±2.14 | `B − A`: `mAP +0.15`, `AP50 −0.74` | [总汇总](runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/wave9_ae_val1531_summary.json) |
| **C**（`obj` + 同类跨录音均值分类） | 43.82±1.27 | 78.77±1.86 | 46.15±1.99 | `C − B`: `AP50 +3.29 (7/8)`, `AP75 −3.00 (1/8)` | [独立复核](experiment/archive/uxo-kd-transfer-audit/wave9/README.md) |
| **D**（`obj` + 真实配对分类 `C1-orig`） | 44.76±1.69 | 78.87±1.32 | 47.49±2.82 | 主比较 `D − E`: **`+0.49 [-1.42, +2.41]`**（`INCONCLUSIVE_WIDE_CI`） | [独立复核](experiment/archive/uxo-kd-transfer-audit/wave9/README.md) |
| **E**（`obj` + 同类跨录音置换分类） | 44.27±2.13 | 77.85±2.60 | 47.31±2.29 | 跨录音置换同样呈 `AP50 ↑ / AP75 ↓` | [总汇总](runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/wave9_ae_val1531_summary.json) |
| *`C1-zs`*（*扩展：Z-Score + `β=0.25`*） | *45.69±1.72* | *78.35±2.67* | *50.49±2.92* | `mAP +1.28 [-0.13, +2.68]`（7/8），同时改了标准化与 `β` | [Wave 2D 汇总](runs/uxo-sonar-regime-fusion-lite/wave2/wave2d_val1531_8seed_summary.json) |

### Wave 9A 零参数局部空域安全门 $g_{\text{spatial}}$ 与 `0.5× Δ` 敏感性消融（仅验证集与外部光学集，零 `Test` 接触）

冻结方案 A（`1.0× Δ`）与事后敏感性消融（`0.5× Δ`）均仅在验证集（16 UXO + 3 RGBS50 冻结模型）与外部光学集（`RGBS2K Train 1,576`、`UIEB 890`）核验，**不得与历史 `Test1449` 混标**。原 Gate 4 严格判定保留未满贯记录（静态 `≤0.2 pp` 且全种子正：`1.0× Δ` 3/12，`0.5× Δ` 8/12）。

| 条件（`Val` pooled `AP50` %） | `UXO B0-SonarAug` 8s（`dinf 76.22`）`Raw → 1.0× → 0.5×` | `UXO B0` 8s（`dinf 46.22`）`Raw → 1.0× → 0.5×` | `RGBS50 Full` 3s（`dinf 21.46`）`Raw → 1.0× → 0.5×` | 证据 |
|---|---|---|---|---|
| 正常 / `hard_clahe_sharp` / 非海雪失焦 | 精确不变（`0.00 pp`，`0/1531` 触发） | 精确不变（`0.00 pp`，`0/1531` 触发） | 精确不变（`0.00 pp`，`0/3945`；`UIEB` 轻触 `1/890`） | [阶段 A 汇总](runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/phaseA_summary.json) |
| `snow_bokeh_d4` / `snow_bokeh_pure` | `65.97 → 75.20 → 76.28` / `64.41 → 75.24 → 76.20` | `36.90 → 44.92 → 46.18` / `35.48 → 44.29 → 46.20` | `20.50 → 21.37 → 21.47` / `20.36 → 21.30 → 21.45` | [半宽消融](runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/ablation-delta-half/ablation_delta_half_summary.json) |
| `snow_clump_d4`（未见不规则絮团） | `66.02 → 71.32 → 75.10`（`0.5×−1.0× +3.78`, 8/8） | `37.22 → 40.27 → 44.20`（`+3.93`, 8/8） | `20.32 → 20.51 → 21.35`（`+0.84`, 3/3） | [Gate 4 复核](experiment/archive/uxo-wave9a-gate4-review/README.md) |
| 表达局限：`streak_d4` / `blur2p5` / `n50` | `65.74 → 65.97 → 66.03` / `72.30` / `68.71` | `37.17 → 37.26 → 37.36` / `42.13` / `41.48` | `20.41 → 20.34 → 20.29` / `21.48` / — | [半宽消融](runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/ablation-delta-half/ablation_delta_half_summary.json) |

### 外部 `RGBS50` 7 类长时序视频流与 `DA-CMOLD` 阶段 2.6/2.7 补齐（2026-12-10 至 2026-12-27）

| 划分与任务 | 关键读数（pooled %） | 证据 |
|---|---|---|
| `RGBS50 Val6518`（7 类，`Test6382` 未读）：离线 C²KD & `A0-SonarAug` | `A0-s11 10.55 mAP / 22.88 AP50`；`M1/M3/M4-S/M4-M` `10.56 / 10.29 / 10.02 / 9.64 mAP`；`A0-SonarAug-s11` `10.26 mAP / 21.66 AP50`（Wave 7C，无增益） | [RGBS50 C²KD](runs/rgbs50-c2kd/README.md) · [Wave 7C](runs/rgbs50-c2kd/A0-SonarAug-s11/summary.json) |
| `RGBS50 Val6518`（3 种子 `s11/23/37`）：静态 `DA-BLOG`（B1）与在线 TTA-KD（B2） | B1 静态 `dual d0−dinf +2.38±0.34 pp AP50`（3/3 正，6 档单调，`b1_gate_passed: false`）；B2 后 60% 条件在线 TTA `DQE` Ep `+5.86` / Con4 `+6.07 pp`（3/3，净光学 `+5.85 pp`） | [B1 汇总](runs/uxo-sonar-regime-fusion-lite/rgbs50-lite/val6518_3seed_summary.json) · [B2 汇总](runs/uxo-sonar-regime-fusion-lite/rgbs50-wave6b-tta/wave6b_summary.json) |
| 6:2:2 `Train2655 / Val885` 阶段 2.6/2.7 完整 3 种子 + `Test885` 一次记分 | `B0` `Val885 64.02±0.44% mAP`；`DA-CMOLD-Lite` `d0 64.21±0.42%`（录音簇 Bootstrap `Δ=+0.16 [-0.14,+0.38]` 跨零）；`Test885 d0` 一次记分 `B0 49.84% → Lite 51.74%`（`+1.90 pp`, 3/3 正，但逐录音均值仅 `+0.03 pp`） | [阶段 2.6](runs/da-cmold-phase26/README.md) · [阶段 2.7](runs/da-cmold-phase27/README.md) · [Test885 记分](runs/da-cmold-phase27/test885_summary.json) |
| `Train2091 / Val725` 声呐标注预算（Core210 / 315 / 420，3 种子） | 纯声呐 vs 光学 KD `AP50`：210 张 `86.28 / 88.62%`、315 张 `87.94 / 88.30%`、420 张 `91.70 / 93.22%`；两臂达到 90% 最低档均为 420 张 | [预算主报告](runs/sonar-core-label-budget/README.md) · [机制拆分](runs/sonar-core-label-budget/mechanisms/README.md) |

## DA-CMOLD 变浊度声光融合与特权蒸馏（Train2655 / Val885，2026-12-09）

6:2:2 录音级划分（`Train2655 / Val885`），本机单卡 `RTX 5060 Ti`、FP32、固定末轮 `actual raw`；**全程未读取、未评价 `Test885`**。单 seed 与双 seed 读数分列如下（单位：%）：

| 模型 | seed | `Val885 d0` mAP / AP50 / AP75 | `Val885 dinf`（纯声呐锚点）mAP | 7 档均值 `avg(d0:dinf)` | OOD 3 档均值 | 证据 |
|---|---:|---|---:|---:|---:|---|
| `Bcam-deg`（退化增强相机 YOLOX-S，50 轮） | 0 | 88.67 / — / —（`d3 87.97 / d4 87.89`） | 0.00 | — | — | [阶段 1](runs/da-cmold-phase1/README.md) |
| `B0`（同卡纯声呐 YOLOX-S + SonarMirror） | 0 / 1 | 63.53 / 97.06 / 76.04（s0）；64.17 / 95.95 / 77.74（s1） | 63.53（s0）/ 64.17（s1） | 63.53 / 64.17 | — | [双 seed 汇总](runs/da-cmold-phase25/multiseed_summary.json) |
| `B1-eq`（路径 A Z-score CMOLD，无预热） | 0 / 1 | 66.13 / 97.66 / 78.87（s0）；58.43 / 95.46 / 62.49（s1） | 66.13（s0）/ 58.43（s1） | 66.13 / 58.43 | 66.13 / 58.43 | [阶段 2](runs/da-cmold-phase2/README.md) · [双 seed 汇总](runs/da-cmold-phase25/multiseed_summary.json) |
| `F-Learn-FiLM`（冻结 `B1-eq` + `DQE-v2` + `BoundedGlobalFiLM`） | 0 / 1 | 66.57 / 97.37 / 79.22（s0）；57.65 / — / —（s1） | 66.13（s0）/ 58.43（s1） | 66.40 / 57.99 | 66.14 / 58.43 | [阶段 2.5](runs/da-cmold-phase25/README.md) · [双 seed 汇总](runs/da-cmold-phase25/multiseed_summary.json) |
| `M-Full-FiLM`（+ 25M `T-Clear-FiLM` 路径 B + 路径 A） | 0 / 1 | 66.62 / 97.66 / 79.56（s0）；57.67 / — / —（s1） | 66.13（s0）/ 58.43（s1） | 66.41 / 57.96 | 66.14 / 58.43 | [阶段 2.5](runs/da-cmold-phase25/README.md) · [工作稿](paper/da_cmold_manuscript.md) |

## Train2077 / Val725 五 seed CMOLD 与实例对齐对照（2026-12-08）

200 轮（52,000 步）末轮 `actual raw`。方法选择仅按 `Val725`（重建标注）；`Test885`（6:2:2 原标注）仅在完训后按规则记分一次，两集合标注体系不同，分数不可直接相减。

| 臂 | seed 数 | `Val725` mAP 均值（范围） | `Test885` mAP（只记分） | 证据 |
|---|---:|---|---|---|
| `A` · 纯声呐 YOLOX-S | 5（0–4） | 24.24%（21.87–26.47） | 24.41%（23.58–24.90） | [2077 主表](experiment/archive/cmold-2077-paper-alignment/README.md) · [记分登记](experiment/results-2026-12-09.md) |
| `C` · 原 CMOLD | 5（0–4） | 28.29%（26.85–29.48，C−A 5/5 为正） | 28.04%（27.27–28.72，C−A 5/5 为正） | [2077 主表](experiment/archive/cmold-2077-paper-alignment/README.md) · [记分登记](experiment/results-2026-12-09.md) |
| `D` · 双端框＋真配实例蒸馏 | 2（0, 1） | 26.87% / 26.90% | 27.49% / 25.66% | [记分登记](experiment/results-2026-12-09.md) |
| `E` · 同类跨录音换配对照 | 1（0） | 20.94% | 未记分 | [记分登记](experiment/results-2026-12-09.md) |
| `W-iou` · `D`＋置信度×相机真值框 IoU 加权 | 1（0） | 27.06%（未超波动门槛，按规则停止） | 27.31% | [质量感知计划](experiment/plans/cmold-quality-aware-kd-2077.md) · [记分登记](experiment/results-2026-12-09.md) |

## Train2655 / Val885 / Test885（2026-11-30）

第 50 轮 actual raw。相机与声呐各用本模态图像和真值框。T/A/B/C 第一轮均为 seed 0。

| 模型 | 模态 | Val885 mAP | Test885 mAP |
|---|---|---:|---:|
| 相机 YOLOX-M | 相机 | 89.53% | 77.43% |
| T · 纯声呐 YOLOX-M | 声呐 | 59.12% | 49.84% |
| A · 纯声呐 YOLOX-S | 声呐 | 58.88% | 50.11% |
| B · 同模态 KD | 声呐 | 60.80% | 50.72% |
| C · CMOLD 多候选 | 声呐 | 54.70% | 50.28% |

[相机结果](runs/camera-teacher-train2655-val885/README.md) · [声呐首轮](runs/sonar-teacher-cmold-2655/test885/README.md) · [两 seed 的原图／镜像分块](runs/sonar-teacher-cmold-2655/combinations/test885/README.md)

下列 4,787 版结果及 CSV 保留各自的冻结划分和权重口径。另有 [Train4787 同卡多候选 A/B](runs/cmold-topk-4787/README.md)，与历史单模型成绩分列。

## 当前 4,787 Train / Val445 / Test608（2026-11-20）

单位为 %，mAP 为 pooled COCO AP@[.5:.95]。各模型采用 seed 0 和第 50 轮 actual raw。相机 S/L 使用 OpenMMLab COCO 初始化，M 使用转换后的 YOLOX 作者 COCO 权重。相机 M 的 Val445 / Test608 由存档预测重组复算。相机 S/L 和纯声呐 S 的 Test608 来自末轮权重补测。

| 模型 | 评价集 | mAP | AP50 | AP75 | mAR@1 | mAR@100 | 结果 |
|---|---|---:|---:|---:|---:|---:|---|
| 纯相机 YOLOX-S | Val445 | 96.22 | 100.00 | 100.00 | 97.19 | 97.19 | [JSON](runs/camera_scale_4787/s/train/monitor_val_actual_raw_epoch050/metrics.json) |
| 纯相机 YOLOX-S | Test608 | 93.57 | 100.00 | 100.00 | 95.58 | 95.58 | [JSON](runs/camera_scale_4787/test608/s/metrics.json) |
| 纯相机 YOLOX-M | Val445 | 96.57 | 100.00 | 100.00 | 97.40 | 97.40 | [JSON](runs/cmhd50_camera_grenade_paired_4787/bomb-val-test-swap/val-metrics.json) |
| 纯相机 YOLOX-M | Test608 | 95.46 | 100.00 | 100.00 | 96.93 | 96.93 | [JSON](runs/cmhd50_camera_grenade_paired_4787/bomb-val-test-swap/test-metrics.json) |
| 纯相机 YOLOX-L | Val445 | 96.53 | 100.00 | 100.00 | 97.47 | 97.47 | [JSON](runs/camera_scale_4787/l/train/monitor_val_actual_raw_epoch050/metrics.json) |
| 纯相机 YOLOX-L | Test608 | 95.02 | 100.00 | 100.00 | 96.77 | 96.77 | [JSON](runs/camera_scale_4787/test608/l/metrics.json) |
| 纯声呐 YOLOX-S | Val445 | 33.57 | 60.53 | 33.02 | 48.14 | 48.17 | [JSON](runs/sonar_s_baseline_4787/val445-epoch50-actual-raw-metrics.json) |
| 纯声呐 YOLOX-S | Test608 | 79.05 | 99.65 | 96.74 | 82.29 | 82.29 | [JSON](runs/sonar_s_baseline_4787/test608/metrics.json) |

[逐类与论文对比](paper/baseline.md) · [数据版本](DATASETS.md) · [指标 CSV](baselines.csv)

## 历史结果口径

2026-11-14整理。数值直接读取既有结果JSON，没有重新运行模型或COCOeval。全部指标为百分数，mAP为pooled COCO AP@[.5:.95]，AR@1与AR@100分列。每一行链接到原结果，数据版本见[数据集索引](DATASETS.md)；另提供[CSV](baselines.csv)与[完整精度JSON](baselines.json)。

不同划分、几何、GT与权重身份的结果分别列出，不合成模型排名。val、train自评、已使用test分开；train自评不能代替泛化证据。

早期原代码表沿用历史评测器加载的epoch200 checkpoint，不冒称本次补评的actual raw；后两表采用已经单独核验的epoch200 actual raw。旧目录`val_raw_epoch200`实际可能为EMA，主表只引用`val_actual_raw_epoch200`。

## 早期原代码：同录音val

| 模型 / 条件 | 集合 | 图像数 | mAP | AP50 | AP75 | AR@1 | AR@100 | 原始结果 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| camera YOLOX-S | val | 830 | 90.25 | 98.97 | 95.75 | N/A | 93.17 | [JSON](legacy_code_results/repro_cmold/t_camera_s/eval_val/ap_summary.json) |
| camera YOLOX-S，train/eval stretch（诊断） | val | 830 | 87.44 | 96.03 | 92.88 | N/A | 89.96 | [JSON](legacy_code_results/repro_cmold/t_camera_s_stretch/eval_val/ap_summary.json) |
| camera YOLOX-S，仅评测stretch（诊断） | val | 830 | 27.12 | 72.16 | 16.25 | N/A | 36.69 | [JSON](legacy_code_results/repro_cmold/t_camera_s/eval_val_stretch/ap_summary.json) |

## 3000对recording-level split

| 模型 / 条件 | 集合 | 图像数 | mAP | AP50 | AP75 | AR@1 | AR@100 | 原始结果 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| camera YOLOX-S 640x384 | train | 1800 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | [JSON](runs/camera_recording_baseline/train/train_actual_raw_epoch200/metrics.json) |
| camera YOLOX-S 640x384 | val | 600 | 64.58 | 80.41 | 75.67 | 69.40 | 69.43 | [JSON](runs/camera_recording_baseline/train/val_actual_raw_epoch200/metrics.json) |
| camera YOLOX-S 640x384 | test | 600 | 78.65 | 89.27 | 84.69 | 79.37 | 79.48 | [JSON](runs/camera_recording_baseline/train/test_actual_raw_epoch200/metrics.json) |
| camera YOLOX-M 640x384 | val | 600 | 67.37 | 86.85 | 79.51 | 70.25 | 70.25 | [JSON](runs/camera_recording_m/train/val_actual_raw_epoch200/metrics.json) |

## 4081对scene扩充版

| 模型 / 条件 | 集合 | 图像数 | mAP | AP50 | AP75 | AR@1 | AR@100 | 原始结果 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| camera YOLOX-M fixed640 | train | 2472 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | [JSON](runs/scene_camera_m_baseline/after_pilot/train/train_actual_raw_epoch200/metrics.json) |
| camera YOLOX-M fixed640 | val | 894 | 89.37 | 97.35 | 95.68 | 91.17 | 91.17 | [JSON](runs/scene_camera_m_baseline/after_pilot/train/val_actual_raw_epoch200/metrics.json) |
| camera YOLOX-M fixed640 | test | 715 | 85.54 | 98.68 | 97.63 | 87.94 | 87.97 | [JSON](runs/scene_camera_m_baseline/after_pilot/train/test_actual_raw_epoch200/metrics.json) |
| sonar YOLOX-S fixed640 | train | 2472 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | [JSON](runs/scene_sonar_s_baseline/after_pilot/train/train_actual_raw_epoch200/metrics.json) |
| sonar YOLOX-S fixed640 | val | 894 | 51.38 | 84.30 | 48.27 | 58.30 | 59.06 | [JSON](runs/scene_sonar_s_baseline/after_pilot/train/val_actual_raw_epoch200/metrics.json) |
| sonar YOLOX-S fixed640 | test | 715 | 67.73 | 90.74 | 76.65 | 74.22 | 74.60 | [JSON](runs/scene_sonar_s_baseline/after_pilot/train/test_actual_raw_epoch200/metrics.json) |

## 对应实验材料与尚无最终结果的项目

- 3000对S/M的[逐类AP/AR](复现/camera-baseline/per-class-baseline-results.md)、[S权重更正](runs/camera_recording_baseline/train/evaluation-weight-correction.json)、[M权重更正](runs/camera_recording_m/train/evaluation-weight-correction.json)。S/M预训练来源不同，不能作纯容量因果比较。
- 4081对的[逐类/录音/场景分析](复现/camera-baseline/scene-expanded-baselines-final-results.md)、[已使用715 test报告](复现/camera-baseline/scene-baselines-test715-results.md)。相机与声呐使用各自GT，指标差不能称蒸馏收益。
- 10epoch camera-M pilot是独立诊断，不与200epoch run拼接；见[pilot报告](复现/camera-baseline/camera-m-pilot-distribution.md)。
- 早期workstation camera-S fixed640 / sonar-S在本次发布依据的记录中没有最终actual raw结果，不能补写成完成，见[部署记录](DataSet/workstation_baselines/README.md)。
- 5,229 对 camera-M 的历史发布快照仅含启动与迁移证据，见[阶段记录](README.md#历史教师部署快照4138-train--val573)。
- 更早的E11、R0/R1/R2、多seed及融合历史保留在原代码[实验台账](../doc/experiments.md)与[历史日志](../doc/logs/)。这些记录涉及不同blob/all、val/val_id、平台与任务；本次没有重新核验全部原始产物，不搬入上方统一口径表。

这张表只登记已有模型成绩，不把完美GT/错类合成控制的AP当成训练模型指标。所有test结果均来自已有评价文件，当前整理没有读取原研究test图像或标注、没有新评价或调参。
