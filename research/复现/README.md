# 复现与审计

先从 [论文基线表](../paper/baseline.md)、[实验结果](../experiment/results-2026-12-29.md)、[测评协议](../experiment/evaluation-2026-12-29.md) 和 [数据说明](../dataset.md) 查当前口径。当前 4,787 Train / Val445 / Test608 的运行入口为 [相机 S/M/L](../ARTIFACTS.md#workflow-local-artifacts) 和 [纯声呐 S](../ARTIFACTS.md#workflow-local-artifacts)。

| 目录 | 内容 |
|---|---|
| [cmold-independent/](cmold-independent/README.md) | CMOLD 独立复现已归档。[本机数据与 5090 接入](cmold-independent/local-access-2026-12-06.md)记录原环境。[开训确认单](../ARTIFACTS.md#workflow-local-artifacts)组织本轮独立实现和验收。[首次预检](cmold-independent/CMOLD-independent-preflight.md)保留初次核对记录。 |
| [sonar-paper-alignment/](sonar-paper-alignment/README.md) | Train2655 声呐 A/B/C/F 的论文、实际部署与代码审计，包含 Val885 复算和全量教师软目标检查。 |
| [camera-baseline/](camera-baseline/README.md) | 早期 camera-only teacher 复现总报告，后来积累了声呐基线、配对与标注审核、投影诊断等证据。各阶段的划分和状态以对应报告为准。 |
| [training-dashboard/](../ARTIFACTS.md#workflow-local-artifacts) | 实验看板改版及验证。 |
| [repository-publication/](repository-publication/github-baseline-release.md) | 研究发布副本和 GitHub 基线发布记录。 |

以下按研究问题查报告。历史数据版本、访问记录和失败案例保留原路径。新增结果先登记到 experiment，具体复现证据进入相应目录。

## 声呐几何、时间同步与投影

- [原始设置、标定与AprilTag尺寸/布局记录追查](camera-baseline/gopro-control-records.md)
- [GoPro实际模式、水下畸变模型与独立几何控制](camera-baseline/gopro-imaging-model.md)
- [mortar 固定模型注册：实测结果与失败定位](camera-baseline/mortar-fixed-registration.md)
- [迫击炮flyby现有来源处理](camera-baseline/mortar-flyby-recovery.md)
- [新采集：移动双目—声呐平台对固定目标的3D投影需求](../ARTIFACTS.md#workflow-local-artifacts)
- [已有较好标注辅助3D投影：实际求解与交付](camera-baseline/sonar-box-guided-registration.md)
- [相机—ARIS 连续配对与 gantry 时间核对](camera-baseline/sonar-camera-continuous-timing.md)
- [2026-11-12 并排图左右方向说明](camera-baseline/sonar-display-direction-clarification.md)
- [原点来源、端部固定注册与逐录音几何检查](camera-baseline/sonar-endpoint-registration.md)
- [固定 mesh→target：直接声呐投影、符号核验与跨轨迹 QA](camera-baseline/sonar-fixed-mesh.md)
- [固定注册改进：三类实际拟合与40录音检查](camera-baseline/sonar-fixed-registration-refinement.md)
- [剩余四条开发录音的时间核对](camera-baseline/sonar-four-recording-timing.md)
- [sonar_gantry_gap_origin：gantry记录空档的来源与同步决定](camera-baseline/sonar-gantry-gap-origin.md)
- [sonar_gantry_onset_sampling_audit：运动首记录不等于真实起点](camera-baseline/sonar-gantry-onset-sampling-audit.md)
- [我方独立几何注册：执行结果与未通过项](camera-baseline/sonar-independent-registration.md)
- [3D模型注册与标定一致性核查](camera-baseline/sonar-model-registration-consistency.md)
- [原因追查与CMHD对齐：gantry时间对应的新证据](camera-baseline/sonar-motion-paper-alignment.md)
- [声呐大致位置为何仍不对：原点与尺寸约束诊断](camera-baseline/sonar-origin-envelope.md)
- [CMHD式声呐标注：本地投影链审计结果](camera-baseline/sonar-projection-chain-audit.md)
- [声呐3D投影错误：原因核查与本轮停止结论](camera-baseline/sonar-projection-root-cause.md)
- [三维首交点对照：能改变远边，不能单独修正横向注册](camera-baseline/sonar-ray-visibility.md)
- [从观测可辨识性重新检查3D注册](camera-baseline/sonar-registration-alternative-diagnosis.md)
- [固定模型注册与声呐框：解决方法及已完成验证](camera-baseline/sonar-registration-methods.md)
- [RGB辅助3D注册试验：对应不足，未进入声呐投影](camera-baseline/sonar-rgb-pose-pilot.md)
- [连续画面 AprilTag 稳定性与相机模型审计](camera-baseline/sonar-tag-continuous-camera.md)
- [sonar_translation_onset_human_review：第二段人工判断与自动触发复查](camera-baseline/sonar-translation-onset-human-review.md)
- [换视角后的注册失配：时间、位姿与图像运动核查](camera-baseline/sonar-view-consistency.md)

## 标注、配对样本审核与回波框

- [标注不确定性的原则性处理：候选路线](../ARTIFACTS.md#workflow-local-artifacts)
- [已有 camera GT 全量可视化导出](camera-baseline/camera-annotation-export.md)
- [Camera 标注疑点与声呐待办](camera-baseline/camera-annotation-pending.md)
- [四条优先录音双端候选复核](camera-baseline/four-recording-paired-annotation-review.md)
- [燃烧弹框差异：训练覆盖与标注目视复核](../ARTIFACTS.md#workflow-local-artifacts)
- [grenade_blind_reannotation_pilot：用户第一轮结果](../ARTIFACTS.md#workflow-local-artifacts)
- [燃烧弹未参与当前权重训练的录音候选](../ARTIFACTS.md#workflow-local-artifacts)
- [高 IoU 下 AP 下降与标注不确定性](../ARTIFACTS.md#workflow-local-artifacts)
- [paired_assistant_expansion：助手直接双端审核](camera-baseline/paired-assistant-expansion-results.md)
- [paired_assistant_full_review：2931对选入、352对备用，按用户决定保留缺额](camera-baseline/paired-assistant-full-review-results.md)
- [六条mortar录音的双端审核结果](camera-baseline/paired-assistant-mortar-results.md)
- [paired_assistant_remaining：继续双端逐帧审核](camera-baseline/paired-assistant-remaining-results.md)
- [bomb 剩余录音双端审核](camera-baseline/paired-bomb-remaining-review.md)
- [paired_bomb_truncated：纠正完整相机门槛，182317保留146对](camera-baseline/paired-bomb-truncated-results.md)
- [124915完整下环复审P](camera-baseline/paired-grenade-complete-ring.md)
- [grenade 接受框的单独只读复核](camera-baseline/paired-grenade-readonly-qa.md)
- [grenade 七条剩余录音的相机—声呐逐页审核](camera-baseline/paired-grenade-remaining-review.md)
- [三条 mortar 补充审核的独立抽查](camera-baseline/paired-mortar-independent-qa.md)
- [六条后期 mortar 配对审核](camera-baseline/paired-mortar-late-review.md)
- [双模态可见目标标注扩展：阶段结果，未达到论文规模](camera-baseline/paired-visible-expansion-results.md)
- [初始自动框为何大面积不合适：来源核查与流程纠正](camera-baseline/sonar-initial-candidate-audit.md)
- [声呐人工筛选与修框入口](camera-baseline/sonar-manual-curation.md)
- [sonar_visible_annotation：DS Flash直接声呐标注](camera-baseline/sonar-visible-annotation-results.md)
- [camera_temporal_all：全量执行前登记](camera-baseline/annotation-issues/camera-temporal-all-registration.md)
- [camera_temporal_all：全量重建与核验](camera-baseline/annotation-issues/camera-temporal-all-results.md)
- [旧导出EOF缓存样本：补充恢复登记](camera-baseline/annotation-issues/camera-temporal-cache-resolution-registration.md)
- [camera_temporal_pilot：执行前登记](camera-baseline/annotation-issues/camera-temporal-pilot-registration.md)
- [camera_temporal_pilot：重建与核验结果](camera-baseline/annotation-issues/camera-temporal-pilot-results.md)
- [camera 时间对应重建方案](camera-baseline/annotation-issues/camera-temporal-rebuild-plan.md)
- [完整本地源的 SD/FHD 时间错位原因审计](camera-baseline/annotation-issues/full-source-timing-cause-audit.md)
- [完整本地来源的时间审计登记](camera-baseline/annotation-issues/full-source-timing-plan.md)
- [Camera错位的原因追溯：已定位到发布数据，最初机制仍未知](camera-baseline/annotation-issues/mortar-camera-cause-review.md)
- [Mortar camera 标注错位：首批确认与范围登记](camera-baseline/annotation-issues/mortar-camera-misalignment.md)
- [已实测定位：SD/FHD片段起点不同，复用帧序号导致camera框错位](camera-baseline/annotation-issues/sd-fhd-temporal-mismatch-findings.md)
- [SD/FHD对应追查：诊断登记](camera-baseline/annotation-issues/sd-fhd-trace-plan.md)

## 数据来源、扩充与 recording-level split

- [全94录音审计：38不是双模态素材上限](camera-baseline/all94-recording-coverage-audit.md)
- [182317 原相机库存与完整可见数量上限独立审计](camera-baseline/bomb182317-camera-coverage-audit.md)
- [采用CMHD数据准备思路：先完成声呐标注准入](camera-baseline/cmhd-dataset-preparation-order.md)
- [数据与划分审计：camera-only teacher](camera-baseline/data-and-split-audit.md)
- [数据、划分与 test 设计的证据复核](camera-baseline/data-protocol-evidence-review.md)
- [扩充相机—声呐共用录音与覆盖优先划分](camera-baseline/expanded-paired-recordings.md)
- [四条新增录音配对扩充：393对已导出，合计5229对](camera-baseline/four-recording-paired-expansion-5229.md)
- [双模态配对扩充与重新划分：4836对](camera-baseline/paired-expanded-resplit-4836.md)
- [配对扩充容量：397是抽样预审数，不是素材上限](camera-baseline/paired-expansion-capacity.md)
- [新配对候选能否覆盖上次弱场景](camera-baseline/paired-expansion-weak-scene-coverage.md)
- [论文数量与声呐—相机配对交付](camera-baseline/paired-paper-scale.md)
- [场景覆盖优先的配对集：5254 对](../ARTIFACTS.md#workflow-local-artifacts)
- [94条录音扩充审核与时间映射更正](camera-baseline/recording-expansion-94-audit.md)
- [场景分层配对数据扩充](camera-baseline/scene-stratified-paired-expansion.md)
- [按场景分层的 recording-level split 候选](camera-baseline/scene-stratified-recording-split.md)
- [SD规模、配对与声呐准备顺序](camera-baseline/sd-pairing-and-sonar-preparation.md)
- [训练集场景覆盖复核](camera-baseline/train-scene-coverage-confirmation.md)
- [上次弱场景的训练覆盖与5229对重划分](camera-baseline/weak-scene-coverage-resplit-5229.md)

## 论文协议、实现与基线审计

- [Camera-only teacher：分支与配置独立审计](camera-baseline/branch-and-config-audit.md)
- [更正：CMHD声呐标注不以完整GoPro标定为前置](camera-baseline/cmhd-sonar-route-correction.md)
- [CMHD训练超参数原文与配置逐项核对](../ARTIFACTS.md#workflow-local-artifacts)
- [CMOLD相机教师与YOLOX KD对照的区分](camera-baseline/cmold-camera-teacher-clarification.md)
- [compact后续baseline建议（未启动）](../ARTIFACTS.md#workflow-local-artifacts)
- [compact模型与CMOLD、CMHD指标对照](../ARTIFACTS.md#workflow-local-artifacts)
- [5254 对配对集开训前复验](../ARTIFACTS.md#workflow-local-artifacts)
- [当前四项baseline的有效性审查](camera-baseline/current-experiment-integrity-audit.md)
- [当前相机教师与相关论文baseline并列](camera-baseline/current-teacher-paper-comparison.md)
- [Camera-only teacher：实现证据复核与新增勘误](camera-baseline/implementation-evidence-review.md)
- [Camera-only teacher：本机结果、失败证据与泛化边界](camera-baseline/results-and-failure-evidence.md)
- [论文如何处理声呐尺寸、缩放与补边](camera-baseline/sonar-input-size-literature.md)
- [UXO 可用性、CMHD 标注流程与 beam 符号复核](camera-baseline/sonar-literature-recheck.md)

## 历史训练、评估与误差分析

- [camera-only YOLOX-M 10轮分布诊断](camera-baseline/camera-m-pilot-distribution.md)
- [camera S冻结test首次评价](camera-baseline/camera-s-test-results.md)
- [test普通炸弹与地面炸弹预测复核](camera-baseline/camera-test-bomb-review.md)
- [相机test为何仍未达到训练集表现](camera-baseline/camera-test-generalization-explanation.md)
- [错分val与训练外观近邻并排复核](camera-baseline/camera-train-neighbor-review.md)
- [camera S训练自评与val落差排查](camera-baseline/camera-train-val-gap.md)
- [camera S两条val录音预测复核](camera-baseline/camera-two-recording-review.md)
- [CMHD公开超参50轮相机教师完成结果](../ARTIFACTS.md#workflow-local-artifacts)
- [cmhd50_camera_test518](../ARTIFACTS.md#workflow-local-artifacts)
- [74 燃烧弹补帧后的诊断与公开数据基线处理](../ARTIFACTS.md#workflow-local-artifacts)
- [compact 两项基线完成核验](../ARTIFACTS.md#workflow-local-artifacts)
- [compact_sonar_s_student 的 val 错误分析](../ARTIFACTS.md#workflow-local-artifacts)
- [compact test518 相机燃烧弹指标解释](../ARTIFACTS.md#workflow-local-artifacts)
- [compact_test518：两个末轮模型的 test 结果](../ARTIFACTS.md#workflow-local-artifacts)
- [按用户指定表格汇总baseline指标](camera-baseline/per-class-baseline-results.md)
- [冻结epoch200 raw的715对test评价](camera-baseline/scene-baselines-test715-results.md)
- [新版camera-M/sonar-S执行适配](camera-baseline/scene-expanded-baseline-implementation.md)
- [4081对单模态baseline方案严重问题审查](camera-baseline/scene-expanded-baseline-plan-review.md)
- [场景扩充后两项200epoch baseline结果](camera-baseline/scene-expanded-baselines-final-results.md)
- [camera-only YOLOX-M教师：5090部署与启动证据](camera-baseline/weak-coverage-camera-m-5090-deployment.md)
- [当前相机教师迫击炮 val 低分诊断](../ARTIFACTS.md#workflow-local-artifacts)
- [weak coverage 两项基线完成核验](../ARTIFACTS.md#workflow-local-artifacts)
