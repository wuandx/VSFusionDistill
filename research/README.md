# 研究进展与证据入口

更新于 2026-12-29。12 月 9 日以来完成了 `Train2655 / Val885` 阶段 2.6/2.7 与空间几何收尾、Core210/315/420 标注预算机制对照、以及面向**声呐外观域漂移**的 UXO 新划分（`Train1445 / Val1531 / Test1449`，17/19/20 条录音互斥）全套实验闭环，涵盖退化感知声光门控 **DA-BLOG**（8 种子验证与 `Test1449` / `clean-13` 一次性记分）、强基线 `SonarAug` 与 `GenericAug` 边界审计（Wave 7A/7B/7C）、空频门控负对照（Wave 8A/8B）、零参数局部空域安全门 $g_{\text{spatial}}$ 与 $\Delta$ 半宽敏感性消融（Wave 9A，4 套水下数据集 × 19 冻结模型，未触碰测试集）、时序在线自蒸馏（Wave 6/6A/6B/6C）与离线蒸馏 `A–E × 8 种子` 归因对照（Wave 9，48 份模型与末轮探针，未触碰 `Test1449`），以及系统改稿蓝图。

| 方向与口径 | 核心读数与证据强度 | 证据入口 |
|---|---|---|
| UXO 跨声呐外观域 `DA-BLOG` 主方法（`Train1445 / Val1531`，8 种子，含历史 `Test1449` 一次盲测） | 纯声呐 `B0` 在未见外观域骤降（`Val1531 AP50 46.22%`），叠加极轻量 `DA-BLOG`（`52,898` 参数，`34.56 FPS`）后 `d0` 达 `63.67%`（`+17.45 pp`，8/8 正），`Test1449 / clean-13` 分别达 `+6.14 / +9.13 pp`；结合 `SonarAug` 强底座（`76.22%`）后 `Val1531 / Test1449 / clean-13` 达 `86.17% / 70.71% / 71.10%`（相对 `dinf` 均 8/8 正，`+9.95 / +5.04 / +6.21 pp`），三档 OOD（极浑面纱/高频海洋雪/暗泥）门值 `0.0000–0.0056` 零掉点；在普通增强 `GenericAug` 底座（3 种子）上亦独立提升 `+14.03 pp`（3/3 正） | [8 种子主运行](runs/uxo-sonar-regime-fusion-lite/8seed-b8/test1449_summary.json) · [强底座 8 种子](runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/val1531_8seed_summary.json) · [强底座规则与消融](runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/controls-val1531/summary.json) · [GenericAug 对照](runs/uxo-sonar-regime-fusion-lite/wave7-generic-aug-lite/val1531_3seed_summary.json) |
| 声呐增强边界审计（Wave 7A/7B/7C，`Val1531 / Val885 / RGBS50 Val6518`） | `Val1531` 3 种子消融中普通增强 `GenericAug` 即达 `70.15%`（`+18.51 pp` vs `B0`），`SonarAug` `75.95%` 相对 `GenericAug` 差 `+5.80 [-19.89, +31.49]` 跨零；原 6:2:2 `Val885`（Wave 7B）`AP50 +1.69 / mAP −0.60 pp`；外部 `RGBS50 Val6518`（Wave 7C，s11）`ΔAP50 −1.21 / ΔmAP −0.29 pp`；据此将 `SonarAug` 定位于强基线训练配置而非普适声学算法 | [Wave 7 汇总](runs/uxo-sonar-regime-fusion-lite/wave7-sonaraug-audit/wave7a_7c_summary.json) · [分工与边界复核](experiment/archive/uxo-sonaraug-paper-review/README.md) · [文献溯源](related_work/notes/sonaraug-provenance.md) |
| 离线蒸馏 `A–E × 8 种子` 受控归因（Wave 9，`Val1531`，零 `Test1449` 接触） | 48 份模型独立复算（误差 `2.22×10⁻¹⁶`）与梯度探针核验：主比较 `D − E` 的 `mAP` 差 **`+0.49 [-1.42, +2.41]`**（5/8 正），判定 `INCONCLUSIVE_WIDE_CI`；固定 `objectness` 后 `D − B`（`+3.39`）与 `C − B`（`+3.29`）`AP50` 增量相近且低/高 IoU 分段呈双向抵消（`D − B` 低五档 `+2.26`、高五档 `−1.85`）；独立复核已更正机制边界（C/E 仍保留逐帧 `objectness`，第 10–50 轮低 IoU 匹配约 `0.0195%`） | [Wave 9 归因报告](runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/wave9_ae_val1531_report.md) · [独立复核与更正](experiment/archive/uxo-kd-transfer-audit/wave9/README.md) · [48 份探针](runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/epoch50_ae_grad_probes.json) |
| 多像素散射压力测试与零参数局部空域安全门 $g_{\text{spatial}}$（Wave 8A/8B & Wave 9A，零 `Test` 接触） | 频域门控（Wave 8A/8B）判定 `NO-GO`；局部纯空域安全门 $g_{\text{spatial}}$（`0` 可训参数、`1.25 ms/帧`）在 4 套光学集（UXO / RGBS50 / RGBS2K / UIEB 890）正常与强锐化图上 `0.00%`（UIEB 轻触 `1/890`）误伤，冻结 `1.0× Δ` 对失焦海雪 `bokeh_d4/pure` 追回 `+9.22/+10.83 pp`（8/8 正，Gate 4 保留原未满贯记录 3/12）；`0.5× Δ` 独立消融将未见絮团 `clump_d4` 再拉升 `+3.78/+3.93/+0.84 pp`，并拆明 `streak/blur2p5/n50` 属固定尺度各向同性四特征的表达局限 | [Wave 9A 预登记与闸门](experiment/plans/wave9a-dablog-v2-gspatial-phaseA-20261228.md) · [Gate 4 复核](experiment/archive/uxo-wave9a-gate4-review/README.md) · [半宽消融汇总](runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/ablation-delta-half/ablation_delta_half_summary.json) · [Wave 8B 归因](runs/uxo-sonar-regime-fusion-lite/wave8b-local-sf-audit/stage2_detection_and_stress.json) |
| 外部 `RGBS50` 跨数据集验证与时序在线自蒸馏（Wave 3 / 6 / 6A / 6B / 6C） | `RGBS50 Val6518`（7 类，`Test6382` 未读）：离线 C²KD 无增益；静态 `DA-BLOG` `dual d0−dinf +2.38 pp`（3/3 正，未过 `+4.0` 门槛记 `b1_gate_passed: false`），后 60% 在线 TTA-KD 条件诊断 `+5.86/+6.07 pp`（净光学 `+5.85 pp`）；UXO 在线 TTA-KD 在 `Val1531` 8 种子达 `+5.90/+10.72 pp`（8/8 正），但 `Test1449` 盲测（Wave 6C）未复现整体正向收益（OOD 全程 0 更新 / 0.00 pp 掉点） | [RGBS50 静态](runs/uxo-sonar-regime-fusion-lite/rgbs50-lite/val6518_3seed_summary.json) · [RGBS50 在线 TTA](runs/uxo-sonar-regime-fusion-lite/rgbs50-wave6b-tta/wave6b_summary.json) · [UXO Wave 6C 盲测](runs/uxo-sonar-regime-fusion-lite/wave6c-test1449/test1449_8seed_summary.json) · [Wave 6A 复核](experiment/archive/uxo-wave6a-audit-20261219/README.md) |
| 论文初稿、汇报稿与三主线改稿蓝图 | 现有 12 月 17 日完整中文初稿与五幅主图；12 月 29 日完成三主线重排改稿蓝图（Wave 9 已全部填入，待确认后启动全文改写） | [论文初稿](paper/da_cmold_sonar_regime_manuscript.md) · [汇报讲稿](paper/da_cmold_sonar_regime_talk.md) · [改稿蓝图](experiment/plans/manuscript-revision-blueprint-20261228.md) · [论文主图](paper/figures/sonar_regime/) |

- [最新实验结果（12-09 晚至 12-29）](experiment/results-2026-12-29.md) · [最新测评协议（12-10 至 12-29）](experiment/evaluation-2026-12-29.md) · [最新交接记录（12-09 晚至 12-29）](handoff-2026-12-29.md)
- [12-09 实验结果快照](experiment/results-2026-12-09.md) · [12-09 测评协议快照](experiment/evaluation-2026-12-09.md) · [12-09 交接快照](handoff-2026-12-09.md)
- [11-30 实验结果快照](experiment/results-2026-11-30.md) · [11-30 测评协议快照](experiment/evaluation-2026-11-30.md) · [11-30 交接快照](handoff-2026-11-30.md)

## 2026-12-09 阶段概览（DA-CMOLD 阶段 0–2.5 & 2,077 五 seed）

更新于 2026-12-09。该阶段在 6:2:2 录音级划分（`Train2655 / Val885`，**未读取 `Test885`**）上推进退化感知声光动态融合与跨模态特权蒸馏（**DA-CMOLD**，阶段 0–2.5 已完成，阶段 2.6 预登记进行中），同时完成了 2,077 口径五 seed CMOLD 对照及实例对齐／质量感知蒸馏（`Val725` 主判据，`Test885` 只记分不调参）、Core210/Core420 伪标签质检与 RGBS2K 外部候选定位复验。

| 方向与口径 | 核心读数与证据强度 | 证据入口 |
|---|---|---|
| DA-CMOLD 阶段 0–1（`Train2655 / Val885`，seed 0） | 证实清晰相机教师在 $\tau=2$ 下分类近 one-hot（99.59% 格点 $\ge 0.99$）、`d3` 重浑互毒害（`Rule-Fixed` −2.39 mAP）；退化增强相机 `Bcam-deg` 将 `d3` 从 `16.07%` 提至 `87.97%`；`Global-FiLM` 打破早期融合惰性（`d0 AP75` 超自身 `dinf` +1.59 点） | [阶段 0](runs/da-cmold-phase0/README.md) · [阶段 1](runs/da-cmold-phase1/README.md) |
| DA-CMOLD 阶段 2–2.5（`Train2655 / Val885`，seed 0 与 seed 1 复核） | `DQE-v2` 门控在 2 个 seed 上均严格 7 档单调、偏色漂移 `0.07–0.75` 点、`dinf` 与 3 档 OOD（含高频 `ood_marine_snow`）零毒害；剪除破坏排序的 `TADF` 后，seed 0 上 `B1-eq` 达 `66.13%`（超 `B0` +2.60）、`M-Full-FiLM` 达 `d0 66.62% / AP75 79.56%`，**但 seed 1 上 `B1-eq` 塌陷至 `58.43%`（`B0` 为 `64.17%`）并触发强教师闸门**，阶段 2.6 正检验 KD 预热 `B1-warm` 与前景语义融合 `SGF` | [阶段 2](runs/da-cmold-phase2/README.md) · [阶段 2.5](runs/da-cmold-phase25/README.md) · [双 seed 汇总](runs/da-cmold-phase25/multiseed_summary.json) · [阶段 2.6 预登记](experiment/plans/da-cmold-phase26.md) |
| DA-CMOLD 论文工作稿与图表 | 完整整理阶段 0–2.5 正负面结果、双 seed 敏感性归因、可复现制图脚本与后续几何路线 | [内部工作稿](paper/da_cmold_manuscript.md) · [阶段写作手册](paper/da_cmold_paper_notes.md) · [几何路线](experiment/plans/da-cmold-spatial-geometry-plan.md) |
| 2,077 口径 CMOLD 五 seed 与实例对齐／质量感知蒸馏（`Train2077 / Val725`） | 五个 seed 上 C−A 的 `Val725` mAP 平均 `+4.05`（5/5 为正），`Test885`（只记分）平均 `+3.62`（5/5 为正）；实例对齐 `D` 两个 seed `Val725` mAP `26.87 / 26.90`（跨录音换配 `E-0` `20.94`），IoU 加权 `W-iou`（`27.06`）未超过 `D` 波动范围而按规则停止 | [2077 五对主表](experiment/archive/cmold-2077-paper-alignment/README.md) · [质量感知计划](experiment/plans/cmold-quality-aware-kd-2077.md) · [近期结果登记](experiment/results-2026-12-09.md) |
| 少人工核心与伪标签审计（Core86 / Core210 / Core420） | `Val725` 上 Core420 伪框续训与同成员 A 对照均出现迫击炮录音退化与伪标签质检未过门槛，保留完整负结果与审计链 | [伪标签归档](experiment/archive/sonar-human-pseudo-kd/core420/README.md) · [运行记录](runs/sonar-core420/README.md) |

- [最新实验结果（截至 12-09）](experiment/results-2026-12-09.md) · [最新测评协议（截至 12-09）](experiment/evaluation-2026-12-09.md) · [最新交接记录（截至 12-09）](handoff-2026-12-09.md)
- [11-30 实验结果快照](experiment/results-2026-11-30.md) · [11-30 测评协议快照](experiment/evaluation-2026-11-30.md) · [11-30 交接快照](handoff-2026-11-30.md)

## 2026-11-30 阶段概览（Train2655 / Val885 / Test885）

当前一轮使用双端配对的 Train2655 / Val885 / Test885，已完成相机教师、同卡声呐 A/B/C、22 份学生的冻结测试、蒸馏机制对照及 110049 录音留出。

| 对照 | 结果 | 证据 |
|---|---|---|
| 纯相机 YOLOX-M，末轮 actual raw | Val885 89.53%，Test885 77.43% mAP | [相机教师](runs/camera-teacher-train2655-val885/README.md) |
| 声呐原图训练，双 seed | 纯声呐 A 的平均 Test885 mAP 最高，为 50.04% | [冻结 Test885](runs/sonar-teacher-cmold-2655/combinations/test885/README.md) |
| 声呐镜像训练，双 seed | C＋镜像平均 Test885 mAP 51.39%，相对同 seed A＋镜像平均提高 1.48 个百分点，两 seed 的 AP75 均提高 | [冻结 Test885](runs/sonar-teacher-cmold-2655/combinations/test885/README.md) |
| 蒸馏机制及录音留出 | C objectness-only 在原 Val885 的 mAP 和 AP75 两 seed 同向提高，110049 留出的两项定位主判据随 seed 变号 | [机制对照](runs/sonar-teacher-cmold-2655/kd-mechanisms/README.md) · [录音留出](runs/sonar-teacher-cmold-2655/recording-holdout-110049/README.md) |

- [近期实验结果](experiment/results-2026-11-30.md) · [冻结测评协议](experiment/evaluation-2026-11-30.md) · [当前交接](handoff-2026-11-30.md)
- [数据集与划分](DATASETS.md) · [训练、评价和复算代码](REPRODUCIBILITY.md) · [看板代码](dashboard/README.md)
- [Train4787 多候选消融和 Test608](runs/cmold-topk-4787/README.md) · [历史基线与指标](BASELINES.md) · [历史基线 CSV](baselines.csv)
- [论文与实际代码审计](复现/sonar-paper-alignment/README.md) · [相机实验历史索引](experiment/archive/camera-teacher-experiment-index.md)

## 历史阶段的工作（2026-11-14 快照）

1. 审计CMOLD/CMHD论文与原实现，区分论文事实、原始产物复算和我方选择；[文献核验](related_work/paper-evidence-review.md)。
2. 追查相机SD/FHD时间对应问题，保留原标签与重建血缘；[完整源审计](复现/camera-baseline/annotation-issues/full-source-timing-cause-audit.md)。
3. 扩充配对数据、双端审阅、补标与独立核验，当前5229对、42录音、35保守来源组；[四录音扩充报告](复现/camera-baseline/four-recording-paired-expansion-5229.md)。
4. 完成一版camera-M与sonar-S开发baseline，并按类、录音、场景分析失败；[完整结果](复现/camera-baseline/scene-expanded-baselines-final-results.md)。
5. 针对已知薄弱条件重划分，并在最新train/val启动camera-only YOLOX-M；[划分报告](复现/camera-baseline/weak-scene-coverage-resplit-5229.md)、[启动与迁移](复现/camera-baseline/weak-coverage-camera-m-5090-deployment.md)。

## 历史数据版本（5,229 对）

该阶段使用 `paired_weak_scene_coverage_pan_split`。保守来源组整体分配，不在不同集合之间拆开。

| 集合 | 配对数 | 录音数 | 保守来源组数 |
|---|---:|---:|---:|
| train | 4138 | 33 | 27 |
| val | 573 | 5 | 5 |
| test | 518 | 4 | 3 |
| 总计 | 5229 | 42 | 35 |

八种已登记scene进入train，27种已有scene×z×tilt×roll联合条件覆盖；这不等于覆盖所有设置、视图或物理姿态。floor ellipse和两种bomb flyby无独立留出，test只有三个保守来源组。旧val/test曾用于开发，重新划分不会消除这段历史。新增393对含助手相机标注；7个未决候选没有纳入训练，也不作为负样本。

证据：[协议](DataSet/paired_weak_scene_coverage_pan_split/protocol.json)、[录音表](DataSet/paired_weak_scene_coverage_pan_split/recordings.csv)、[独立核验](DataSet/paired_weak_scene_coverage_pan_split/independent-verification.json)、[完整manifest压缩副本](DataSet/paired_weak_scene_coverage_pan_split/manifest.json.gz)。

## 已完成结果：旧4081对数据版本

两模型均seed0、200epoch、固定epoch200 actual raw，train2472 / val894。指标为pooled COCOeval百分数，各模态使用各自图像和GT。

| 模型 | val mAP@[.5:.95] | val AP50 | val AP75 | val AR@1 |
|---|---:|---:|---:|---:|
| camera-only YOLOX-M | 89.37 | 97.35 | 95.68 | 91.17 |
| sonar-only YOLOX-S | 51.38 | 84.30 | 48.27 | 58.30 |

上述分数不属于最新5229对划分，两个模态的分数差也不代表蒸馏收益。train自评mAP均100%，但flyby和部分录音存在明显val落差。未验证唯一原因。[逐类/逐录音/场景结果](复现/camera-baseline/scene-expanded-baselines-final-results.md)、[原始汇总JSON](runs/scene_baselines_after_pilot_review/results.json)。

旧715对test已按事前方案评价，此后属于已使用测试集：[历史test报告](复现/camera-baseline/scene-baselines-test715-results.md)。新旧test与原研究保留test必须分开，不将其表述为未触碰最终盲测。

## 历史教师部署快照（4,138 Train / Val573）

最新camera-only YOLOX-M采用train4138 / val573，COCO-M fresh backbone/neck、随机三类head、seed0、batch8、200epoch/103600次更新、无增广。固定epoch200 actual raw为主结果，每10epoch仅监测val，EMA单列。

最新已保存的远端启动记录来自2026-11-14 18:09，位置为epoch2的200/518；本地尝试已停止，远端从COCO重新开始，两次日志不拼接。本次发布只整理既有材料，没有实时查询远端，也不据启动记录推断当前仍在训练或已经完成。

证据：[预登记](experiment/archive/weak-coverage-camera-m-training-plan.md)、[数据冻结](runs/weak_coverage_camera_m_teacher/dataset-freeze.json)、[部署报告](复现/camera-baseline/weak-coverage-camera-m-5090-deployment.md)、[独立启动核验](DataSet/weak_coverage_camera_m_5090_deployment/startup-verification.json)。

后续先确认最新run实际完成、epoch200权重身份与val结果，再评估教师可用性与后续蒸馏方案。本次发布没有启动实验、改变划分或新增模型评价。

## 更多记录

- [实验结果登记](experiment/results.md) / [测评协议](experiment/evaluation.md)
- [数据演进与标注来源](dataset.md) / [历史计划](experiment/archive/)
- [论文草稿版本说明](paper/README.md) / [完整交接记录](handoff.md)
- [复现输入与运行边界](REPRODUCIBILITY.md) / [本地产物说明（本地产物说明）](ARTIFACTS.md#artifact-b4ed386eb700)

`publication-manifest.json`记录每个导入文件的源hash与发布hash；`publication-link-rewrites.json`记录本地链接在发布时的改写。历史报告正文保留，发布横幅和链接调整可追踪。正文中的绝对路径是历史运行位置，不能据此认为其他电脑可以直接运行。
