# 当前基线代码

- [da_cmold_spatial_gate.py](da_cmold_spatial_gate.py) · `DA-BLOG v2` 纯 PyTorch GPU 零可训参数第三乘法安全门 `LocalSpatialScatteringGate`（$g_{\text{eff}} = g_{\text{vis}} \cdot g_{\text{conf}} \cdot g_{\text{spatial}}(I_c)$；仅由二维白噪声尺度律与 `Train` 正常/困难正常包络确定四项物理不变量，零合成海雪接触，RTX 5060 Ti `batch=1` `1.25 ms/帧`，vs OpenCV 误差 `2.35×10⁻⁴`）。[阶段 A 预登记与核验](../../experiment/plans/wave9a-dablog-v2-gspatial-phaseA-20261228.md) · [总汇总](../../runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/phaseA_summary.json)
- [run_uxo_wave9_kd_controls.py](run_uxo_wave9_kd_controls.py) & [run_uxo_wave9_kd_controls_5090.sh](run_uxo_wave9_kd_controls_5090.sh) · Wave 9（UXO `SonarAug` 离线蒸馏 A–E 归因对照：`b-obj-only` / `c-cls-mean` / `e-cls-shuf` × `seed 0–7` 共 24 组，复用 Wave 2D 的 A/D，含 4 项输入 SHA-256 校验、D `seed 0` 第 1 轮 181 步 `max_abs_diff = 0.0` 零漂移闸门、零干扰背景误配/SimOTA 重合与第 `1/10/20/30/40/50` 轮固定 64 帧梯度探针，以及 `--probe-only` 末轮横向对比入口，`test_content_read = False`）。[预登记](../../experiment/plans/uxo-wave9-kd-controls-20261228.md) · [自检留证](../../runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/selftest.json)
- [run_uxo_wave7_generic_aug_lite.py](run_uxo_wave7_generic_aug_lite.py) & [run_uxo_wave7_generic_aug_lite_5090.sh](run_uxo_wave7_generic_aug_lite_5090.sh) · `UXO-Wave7-GenericAug-Lite`（冻结 Wave 7A 普通增强 `generic-aug` `seed 0–2` + 原配方 `DA-BLOG` 3 路 5090 并发入口，含 5 项 CUDA 自检与输入权重 SHA-256 强制核验，零 Test 读取）。[预登记](../../experiment/plans/uxo-wave7-generic-aug-lite-20261228.md) · [汇总](../../runs/uxo-sonar-regime-fusion-lite/wave7-generic-aug-lite/val1531_3seed_summary.json)
- [run_uxo_wave7_sonaraug_audit.py](run_uxo_wave7_sonaraug_audit.py) & [run_uxo_wave7_5090.sh](run_uxo_wave7_5090.sh) · Wave 7A（UXO `Val1531` `SonarAug` 物理子项消融：`only-fog` / `only-stripe` / `only-gamma-speckle` / `generic-aug` × `seed 0–2`）与 Wave 7B（UXO 6:2:2 `Train2655/Val885` `b0-622` vs `b0-622-sonaraug` × `seed 0–2`）三路等载 5090 训练入口（含 `--selftest-only` 确定性与零测试集闸门）。[预登记](../../experiment/plans/wave7-sonaraug-boundary-audit-20261227.md)
- [run_rgbs50_wave7c_sonaraug.py](run_rgbs50_wave7c_sonaraug.py) · Wave 7C 外部 7 类 `RGBS50` `A0-SonarAug-s11` 本机 WSL 单变量对照入口（复用冻结 `sonar11.pt` 与 `train/val.jsonl`，仅训练期声呐侧施加确定性 Wave 2 `SonarAug`，`Test6382` 未读，禁传 5090）。[预登记](../../experiment/plans/wave7-sonaraug-boundary-audit-20261227.md)
- [score_uxo_wave6c_test1449.py](score_uxo_wave6c_test1449.py) · Wave 6C（Step C）UXO `Test1449` 与 `clean-13` 唯一一次 8 种子在线自蒸馏盲测记分器（硬编码 `Val1531` 冻结超参、硬防覆写锁、样本/录音零重叠与 16 份权重 SHA-256 校验、4 项运行时硬断言、`clean-13` Continual 独立流转）。[方案](../../experiment/plans/2026_12_18/step4_stepC_uxo_test1449_oneshot_blind_eval.md) · [汇总](../../runs/uxo-sonar-regime-fusion-lite/wave6c-test1449/test1449_8seed_summary.json)
- [run_uxo_wave5_spatial_kd.py](run_uxo_wave5_spatial_kd.py) · Wave 5 同坐标系 `DA-BLOG → SonarAug` 空间一致性蒸馏（`SpatialPairDataset`、`W5-SelfKD-Spatial`、`W5-DABLOG-Spatial`、`--selftest-only` 四项数学闸门）与 [5090 并发入口](run_uxo_wave5_5090.sh)。[方案](../../experiment/plans/2026_12_18/step1_wave5_spatial_dablog_kd.md) · [汇总](../../runs/uxo-sonar-regime-fusion-lite/wave5-spatial-kd/wave5_val1531_3seed_summary.json)
- [民用海洋垃圾 C²KD](marine_debris_c2kd/README.md) · A0/M1/M3 训练、断点恢复、单端导出与原图 COCOeval，已通过 CPU 模拟检查。

- [本机WSL A0–A4入口](run_uxo_sonar_regime_aux_kd_local.sh) · RTX5060 Ti，flock防重复，原GPU venv；本批不使用下方5090历史入口。

- [run_uxo_sonar_regime_aux_kd.py](run_uxo_sonar_regime_aux_kd.py) · 声呐分档A0–A4训练、ROI缓存与梯度/确定性闸门。
- [run_uxo_sonar_regime_aux_kd_queue.py](run_uxo_sonar_regime_aux_kd_queue.py) · seed8–10共15次串行先导；失败即停。
- [5090持久入口](run_uxo_sonar_regime_aux_kd_5090.sh) · [执行登记](../../experiment/plans/uxo-sonar-regime-aux-kd.md) · [运行状态](../../runs/uxo-sonar-regime-aux-kd/README.md)

保留当前camera-M、sonar-S、CMHD50所需入口、评价器及运行依赖。旧weak/scene模块被当前实现调用。场景分层相机教师使用 [run_scene_stratified_camera_m.py](run_scene_stratified_camera_m.py) 构建仅 train/val 的运行包、顺序预检与训练。

全量补帧版用同一入口的 `prepare --expanded`，读取 `flyby-window-expanded` 的 camera Train 与 `scene-stratified-main/full` 的 camera Val，按冻结样本数计算训练步数。

论文规模使用 [相机三组对照](run_recording_paper_scale_teacher.py) 和 [声呐 A/B](run_recording_repartition_early_ab.py)。相机阶段经 [5090 调度入口](../maintenance/recording_paper_scale_5090.py) 启动，选定教师后由 [声呐调度入口](deploy_recording_paper_scale_sonar.py) 锁定同一训练清单和教师原始权重。[实验协议](../../experiment/plans/recording-paper-scale.md)

迁移改变了代码路径和文件hash；旧run的implementation_sha256保持历史身份，不能更新旧hash绕过检查。若需恢复旧执行环境，先使用历史代码包对应版本；未来新run须重新预检并冻结当前实现。整理后的代码未执行训练或远端部署验收。

## CMOLD 独立复现的本机入口

在具有 Windows/5090 网络路由的 Linux 终端运行 `bash tools/baselines/start_cmold_independent.sh`。默认从 `~/cmold-independent-main` 启动干净主会话，也可用 `CMOLD_WORK_DIR` 指定独立目录。启动输入为原论文副本，并关闭子 agent 功能。主会话负责原始数据接入、只读清点、标注和后续实验。同一命令末尾加 `--resume` 可恢复这个独立会话。正式训练以用户确认冻结方案为前提。

[返回工具入口](../README.md)

- [run_sonar_teacher_cmold_2655.py](run_sonar_teacher_cmold_2655.py) · 6:2:2 版声呐 YOLOX 训练，B 使用 [同模态响应 KD](sonar_response_kd_runtime.py)
- [evaluate_sonar_test885.py](evaluate_sonar_test885.py) · 核验末轮 actual raw、复跑 Val885 并评分原冻结声呐 Test885
- [run_sonar_2655_combinations_queue.py](run_sonar_2655_combinations_queue.py) · 镜像、多视图和融合教师的分批训练与同 seed 对照
- [camera_baseline_runtime.py](camera_baseline_runtime.py)
- [cmhd50_runtime.py](cmhd50_runtime.py)
- [evaluate_cmhd50_camera_test518.py](evaluate_cmhd50_camera_test518.py)
- [evaluate_compact_test518.py](evaluate_compact_test518.py)
- [prepare_scene_baselines.py](prepare_scene_baselines.py)
- [run_cmhd50_camera_m_teacher.py](run_cmhd50_camera_m_teacher.py)
- [run_cmhd50_camera_m_teacher_lrfix.py](run_cmhd50_camera_m_teacher_lrfix.py)
- [run_compact_camera_m_teacher.py](run_compact_camera_m_teacher.py)
- [run_compact_sonar_s_student.py](run_compact_sonar_s_student.py)
- [run_sonar_s_baseline_4787.py](run_sonar_s_baseline_4787.py) · 4,787 Train / Val445 的纯声呐 YOLOX-S
- [run_recording_repartition_early_ab.py](run_recording_repartition_early_ab.py) · Train3872 / Val1045 同卡 A/B 的前缀训练及检查点续训
- [run_recording_paper_scale_teacher.py](run_recording_paper_scale_teacher.py) · 三种 Train1800 相机 M 清单同卡比较，Val1045 和固定 Val600；[5090 调度入口](../maintenance/recording_paper_scale_5090.py)
- [per_recording_size_calibration.py](per_recording_size_calibration.py) · 冻结相机预测的逐录音标定，含 2×2 宽高校正及对角对照。[复算入口](../../runs/recording-paper-scale/camera-coverage-controlled/box-calibration/README.md)
- [prepare_camera_frame_spacing.py](prepare_camera_frame_spacing.py) 与 [prepare_camera_recording_coverage.py](prepare_camera_recording_coverage.py) 冻结固定预算的取帧间距及录音覆盖对照。
- [deploy_recording_paper_scale_sonar.py](deploy_recording_paper_scale_sonar.py) · Train1800 声呐 A/B 调度，`uniform --uniform-a` 运行或回收同卡 20 轮纯声呐均匀清单对照。
- [run_rank_kd_4787.py](run_rank_kd_4787.py) · B/C 组训练、预检和末轮 actual raw 导出
- [run_cmold_topk_4787.sh](run_cmold_topk_4787.sh) · Train4787 / Val445 同卡纯声呐与 CMOLD 变长 K 预检、训练和结果汇总
- [evaluate_rank_kd_test608.py](evaluate_rank_kd_test608.py) · B/C 组复跑 Val445 并按 A 的冻结协议补测 Test608
- [deploy_rank_kd_blur_4787.py](deploy_rank_kd_blur_4787.py) · 在 5090 上部署并依次运行 C 组强度诊断、GPU 预检和训练
- [run_camera_scale_4787.py](run_camera_scale_4787.py) · 按当前 M 基线准备相机 S/L 对照并启动预检和训练
- [run_scene_baseline.py](run_scene_baseline.py)
- [run_weak_coverage_camera_teacher.py](run_weak_coverage_camera_teacher.py)
- [run_weak_coverage_sonar_student.py](run_weak_coverage_sonar_student.py)
- [scene_baseline_runtime.py](scene_baseline_runtime.py)
- [weak_coverage_sonar_runtime.py](weak_coverage_sonar_runtime.py)
- [weak_coverage_teacher_runtime.py](weak_coverage_teacher_runtime.py)

- [da_cmold_geom_patha_fork.py](da_cmold_geom_patha_fork.py) · G1 确定性短程核验、共同第 15 轮快照和末轮 Path A 开关对照。[运行登记](../../runs/da-cmold-geom/patha-fork/README.md)
