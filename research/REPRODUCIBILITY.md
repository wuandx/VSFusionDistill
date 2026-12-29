# 复现输入与运行边界

## 2026-12-29 代码与产物更新

- **UXO 声呐外观分档、`DA-BLOG` 8 种子与消融代码**：`tools/maintenance/build_sonar_regime_split.py`（声呐分档清单生成）、`tools/baselines/da_cmold_models.py`（`DQE-v2`、`BayesianLogOddsGate`、9 维 `SF-DQE` 及退化算子）、`tools/baselines/da_cmold_spatial_gate.py`（零参数纯 PyTorch GPU 局部空域安全门 $g_{\text{spatial}}$，冻结 `1.0× Δ`）、`tools/baselines/run_uxo_sonar_regime_fusion_lite.py`、`run_uxo_wave2_sonaraug.py`、`run_uxo_wave7_sonaraug_audit.py`、`run_uxo_wave7_generic_aug_lite.py`、`run_uxo_wave8_sf_dqe_pilot.py`、`run_uxo_wave9_kd_controls.py`、`run_rgbs50_wave3_lite.py`、`run_rgbs50_wave7c_sonaraug.py`，以及 `tools/analysis/` 下对应全套复算、消融、归因与制图脚本（含 Wave 6A/6B/6C 在线 TTA、Wave 8B 空频 4 阶归因、Wave 9A 阶段 A 与 `0.5× Δ` 半宽消融、Wave 9 48 份模型探针与汇总）。
- **实验运行摘要、归因审计与论文工作稿**：12 月 9 日晚以来的 14 个运行目录（`runs/da-cmold-phase26`、`da-cmold-phase27`、`da-cmold-geom`、`sonar-core-label-budget`、`uxo-sonar-regime-*`、`rgbs50-c2kd`、`uxo-sonar-regime-fusion-lite`）与 12 个专题归档目录（`experiment/archive/uxo-*`、`paired-optical-class-confusion` 等）、论文初稿 `paper/da_cmold_sonar_regime_manuscript.md`、讲稿与 `paper/figures/sonar_regime/` 主图、三主线改稿蓝图 [manuscript-revision-blueprint-20261228.md](experiment/plans/manuscript-revision-blueprint-20261228.md)，以及 [results-2026-12-29.md](experiment/results-2026-12-29.md) / [evaluation-2026-12-29.md](experiment/evaluation-2026-12-29.md) / [handoff-2026-12-29.md](handoff-2026-12-29.md)。
- **监控看板更新**：新增 `dashboard/fusion_camera_probe.py`、`c2kd_runs.py`、`aux_kd_probe.py`、`publish_regime_register.py` 与 `test_aux_kd_probe.py`（40 项单元测试全部通过）；公网隧道配置、PID、缓存与内网/公网 IP 均已剥离或脱敏。
- **不随仓库发布项**：全部模型权重（`.pth` / `.pt` / `.npz` 缓存）、原始图像与视频（UXO / RGBS50 / RGBS2K / UIEB 原图）、`复现/cmold-independent/reproduction/` 大型独立副本、编译 PDF/DOCX 与训练临时日志均留在本地环境；各组权重 SHA-256 均留存于对应 `status.json` 与汇总 JSON 中。

## 2026-12-09 代码与产物更新

- **DA-CMOLD 阶段 0–2.6 代码与图表**：`tools/analysis/run_da_cmold_phase0.py`（零训练教师饱和核查与 7 档物理浊度规则基线）、`tools/baselines/da_cmold_models.py`（退化谱算子、`DQE` / `DQE-v2`、`Global-FiLM` / `BoundedGlobalFiLM` / `TADF` 模块）、`tools/baselines/run_da_cmold_phase1.py`、`tools/baselines/da_cmold_phase2.py`、`tools/baselines/da_cmold_phase25.py`、`tools/baselines/da_cmold_phase26.py`，以及论文制图脚本 `paper/figures/make_da_cmold_report_figs.py` 与 `tools/analysis/make_paper_figures.py`。对应运行摘要、逐档评测 JSON 与前置自检位于 `runs/da-cmold-phase0` 至 `runs/da-cmold-phase25`（及 `runs/da-cmold-phase26/selftest.json`）。
- **CMOLD 论文对齐、实例对齐／质量感知蒸馏与伪标签审计**：归档脚本、核验记录与配置快照位于 `experiment/archive/cmold-2077-paper-alignment/`、`experiment/archive/cmold-instance-aligned-kd-2077/`、`experiment/archive/cmold-reproduction-gap/`、`experiment/archive/cmold-single-loss/`、`experiment/archive/sonar-human-pseudo-kd/`，近期结果与协议见 [results-2026-12-09.md](experiment/results-2026-12-09.md) 与 [evaluation-2026-12-09.md](experiment/evaluation-2026-12-09.md)。
- 模型权重（`.pth` / `.pt`）、原始图像视频、工作站/内网端点及正在运行中的训练临时日志不随 Git 仓库发布；权重 SHA-256 指纹保存在各阶段报告与 JSON 摘要中。

## 2026-11-30 代码与产物

- [训练和评价入口](tools/baselines/README.md)涵盖相机 6:2:2、声呐 T/A/B/C、镜像与融合组合及 110049 留出。模型主体和原配置见仓库根目录的 aodet 与 configs；各轮实际配置和冻结权重指纹随相应运行记录保存。
- [分析与复算](tools/analysis/README.md)包含多视图、分数融合与录音留出诊断。历史 5090 部署入口保留在 [tools/maintenance](tools/maintenance/)，其路径和 SSH 别名需要按本机环境配置。
- [近期实验结果](experiment/results-2026-11-30.md)、[测评协议](experiment/evaluation-2026-11-30.md)和[数据及标签清单](DATASETS.md)对应各自的冻结集，包含可用的预测、指标、预检和失败记录。
- [监控看板](dashboard/README.md)提供普通本机服务和前端源码。GitHub 快照提供实验代码与文本产物。图像、视频、权重、远程连接配置及运行缓存保存在原环境。

本次发布是研究记录与脚本快照，不是已经验证的一键训练发行版。模型代码来自原工作区commit `4fadd06829c6c738977639a55b6e44ad0e35ac44`；原目录保持原位。

## 当前结果与测评口径

当前记录提供 4,787 Train / Val445 / Test608 的[划分摘要及哈希](runs/baseline-progress-2026-11-20.json)和相机 S/M/L、纯声呐 S 的[完整基线指标](BASELINES.md)。相机 M 沿用存档预测复算，相机 S/L 和纯声呐 S 的 Test608 来自固定末轮 actual raw 后的补测。[测评协议](experiment/evaluation.md)链接到测试冻结记录。图像、权重和完整的当前划分成员表由工作区保存。

## 2026-11-14 发布快照提供的材料

- `../aodet/`、`../configs/`与原训练/评测代码及其Git历史。
- `tools/`中的workflow处理、训练、评价、核验脚本与相关runtime；脚本原文保留，不在发布过程中执行。
- 历史5229对划分的train/val/test身份列表、录音/保守来源组表、协议、核验与完整manifest压缩副本。
- 历史相机train/val的COCO、dataset与成员/文件hash记录；这些JSON不包含图像文件。
- 已完成开发baseline的结果JSON、逐类/逐录音表、权重身份记录；最新run的冻结、配置与启动证据。

## 仍需准备

原始UXO图像/视频可从[官方来源](https://zenodo.org/records/13778485)取得。我方筛选后的配对图像、助手补标及图像恢复结果仍在本地workflow；仓库没有提供其独立下载地址。仅下载原始UXO不能自动得到我方完整训练输入。

完整manifest位于`DataSet/paired_weak_scene_coverage_pan_split/manifest.json.gz`，解压后SHA256应为`744aff50c0a6d69b4e79003c78262df9c2f1100ee438380cc71f44cc22ba26a5`。相机train/val图像需与`DataSet/camera_weak_coverage_trainval/files-sha256.json`核对。COCO-M初始化权重不随Git发布，身份见冻结与部署记录。

最新部署记录的环境为Python对应远端环境、Torch2.7.1+cu128、torchvision0.22.1+cu128、MMCV2.1.0、MMEngine0.10.7、MMDetection3.3.0、NumPy1.26.4、pycocotools2.0.11、Pillow12.3.0。以[启动核验](DataSet/weak_coverage_camera_m_5090_deployment/startup-verification.json)和[部署报告](复现/camera-baseline/weak-coverage-camera-m-5090-deployment.md)为证据；旧`../env/`属于原代码环境，不能把两者混为同一环境。

## 路径与执行

导入脚本通常以`research/`为ROOT，部分历史脚本含Windows、WSL或远端绝对路径。运行前必须逐项准备数据、核对输入hash并调整部署路径；发布时没有验证跨机器可移植性。部分脚本使用`--repo`、`--checkpoint`等参数，需显式指向对应代码与初始化权重。

有数据导出或服务启动作用的脚本不得仅为阅读仓库而执行；部分产物有防覆盖约束。最新教师任务已有启动记录，发布操作不应重复注册、重启或生成新run。本仓库没有新增训练授权。

actual raw与EMA按实际checkpoint结构区分，不能按目录名推定。旧val/test开发使用史、模态GT区别、数据版本和单seed边界见[测评协议](experiment/evaluation.md)。
