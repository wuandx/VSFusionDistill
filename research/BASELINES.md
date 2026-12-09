# 模型 baseline 结果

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
