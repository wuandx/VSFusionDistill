# 当前运行产物

[2026-12-19 Wave 6A 复核与更正](../experiment/archive/uxo-wave6a-audit-20261219/README.md) · 下表保留原登记。A3 的门控与步长机制尚未隔离，A4 只有跨种子均值严格递增。原判定仍为 `STOP_DIAGNOSTIC_REQUIRED`。

2026-12-16 对部分 SHA256 相同的历史 PNG 和 JPG 使用 NTFS 硬链接。修改单份图片时请写入新文件后替换，原地写入会影响所有链接。

[民用海洋垃圾模拟闭环](../ARTIFACTS.md#workflow-local-artifacts) · 仅模拟权重和工程验收，独立归档。

| 目录 | 用途 |
|---|---|
| [uxo-sonar-regime-fusion-lite/rgbs50-wave6b-tta](uxo-sonar-regime-fusion-lite/rgbs50-wave6b-tta/wave6b_summary.json) | Step B2（`RGBS50` 10 长序列零调参在线 TTA-KD 条件诊断，保留 B1 `false`，`Test6382` 未读，断言全 `0.0`）：`DQE` Ep **`+5.86 pp` (3/3)** / Con4 **`+6.07 pp` (3/3，4 序稳健)**，`SelfKD-NoCam` `-0.01/+0.01 pp`（[净光学 `+5.85 pp`](uxo-sonar-regime-fusion-lite/rgbs50-wave6b-tta/selfkd_control_diag.json)）；OOD `veil 0.0 upd/0.00 pp`、`snow 0.3 upd/-0.00 pp`；注：`Ungated` 在 `RGBS50` 三场景 AP50 更高（`+6.81/+4.57/+5.38 pp`） |
| [uxo-sonar-regime-fusion-lite/rgbs50-lite](uxo-sonar-regime-fusion-lite/rgbs50-lite/val6518_3seed_summary.json) | Step B1（`RGBS50 + DA-BLOG`，`Bcam-deg` 10 ep 热启动 `d0 45.99% / d2 45.94%`，3 种子 `A0-s11/s23/s37`，`Test6382` 未读）：`selftest` 全 `0.0` 通过，`dual d0−dinf` **`+2.38±0.34 pp`（3/3 正，6 档单调）**，`sonar_only` 全 10 档精确 `0.00 pp`；未过 `+4.0 pp` 与 `ood_d5_veil -0.05 pp`（实测 `-0.0855 pp`），严格记为 `b1_gate_passed: false` |
| [uxo-sonar-regime-fusion-lite/wave6c-test1449](uxo-sonar-regime-fusion-lite/wave6c-test1449/test1449_8seed_summary.json) | Wave 6C（Step C：UXO `Test1449` & `clean-13` 后 60% 唯一一次 8 种子在线自蒸馏盲测，锁死超参，`test_content_read = True`，禁回调参数）：全部断言 `0.0` 通过、防覆写锁已验证；两档 OOD 均 **`0.0` 更新 / `0.00 pp`** 零毒害；整体 `d0` 未复现 `Val1531` 收益（`B0-SonarAug`: `T1449` Ep `-2.38 pp`/Con4 `+0.32 pp`/Con3 `-1.13 pp`, `C13` Ep `-0.11 pp`/Con4 `-1.49 pp`；`B0`: `T1449` Ep `+0.04 pp`/Con4 `+0.19 pp`, `C13` Ep `+1.78 pp`/Con4 `+1.24 pp`），`heavy_stripe` 与 `floor_flyby` 上连静态 `Oracle-Clear-DABLOG` 亦低于 `Frozen-Base`；`Oracle` 全体仍 `+7.41~+9.00 pp`（8/8 正） |
| [uxo-sonar-regime-fusion-lite/wave6a-ablations](uxo-sonar-regime-fusion-lite/wave6a-ablations/wave6a_gate_verdict.json) | Wave 6A（Step A：8 种子加固 + `Tent`/`Self-PL` + 混合交替流 + 清水预算扫描，零重训，锁死超参）：`A1`（8 种子 Ep `+5.90/+10.72 pp`, Con4 `+6.73/+11.56 pp`, `8/8` 正，OOD `0.00 pp`）与 `A2`（完胜 3 单模态负迁移基线 `+6.12~+16.90 pp`, `8/8` 正）**全过**；`A3`（毒帧 `0` 更新且全正，但 `snow_clear_veil` 受 `Ungated g_eff=1.0` 步长与 `has_fg` 过滤影响未反超）与 `A4`（单调 8/8 正，`K=10` 回收 `59.37%/49.36%`，`K=15` 达 `75.02%/62.12%`）触发机制核查，判定 **`STOP_DIAGNOSTIC_REQUIRED`**，`Test1449` 保持未读 |
| [uxo-sonar-regime-fusion-lite/wave6-online-tta](uxo-sonar-regime-fusion-lite/wave6-online-tta/wave6_summary.json) | Wave 6（`DA-BLOG` 退化门控在线自蒸馏 `Online TTA-KD`，零底座重训），`Val1531` 前 40% 适应 → 后 60% 全黑 `dinf`，判定 **`GO`**：`B0-SonarAug` Episodic `77.58→82.71%`（`+5.13 pp`, 3/3 正）、Continual 4 序均值 `83.36%`（`+5.78 pp`）；`B0` Episodic `49.99→59.73%`（`+9.75 pp`, 3/3 正）、Continual `60.04%`（`+10.05 pp`）；OOD `0/610` 更新精确 `0.00 pp` 掉点；`Test1449` 全程未读（`test_content_read = False`） |
| [uxo-sonar-regime-fusion-lite/wave5-spatial-kd](uxo-sonar-regime-fusion-lite/wave5-spatial-kd/wave5_val1531_3seed_summary.json) | Wave 5（同坐标系 `DA-BLOG → SonarAug` 空间一致性蒸馏，3 种子 `seed 0–2` × 9,050 步），四项自检闸门通过（[selftest.json](uxo-sonar-regime-fusion-lite/wave5-spatial-kd/selftest.json)），6 组完整核验 `Test1449` 未读（`new_test_read = False`）。`W5-DABLOG-Spatial` `77.82 ± 4.52% AP50` vs `W5-SelfKD-Spatial` `78.07 ± 3.26%`（配对差 `-0.25 pp`, 未过第 5 节条件 2 `>= +0.5 pp`），判定 **`NO-GO`**（不扩至 8 种子） |
| [uxo-sonar-regime-kd-stage2](uxo-sonar-regime-kd-stage2/README.md) | 声呐分档线阶段 2，**2026-12-13 已启动 24 次运行**（同卡串行，约 10.9 小时）。七条前置闸门全部通过：确定性可达（两套 KD 权重逐位一致、零非确定算子告警）、开销 1.133× → 走确定性分支，阶段 1 读数不并表 |
| [uxo-sonar-regime-kd](uxo-sonar-regime-kd/README.md) | 声呐分档线阶段 1：8 臂 + 1 零 KD 权重对照，**无法判定**。同配方同 seed 两次读数差 16.49 点（59.75% / 43.26%），训练噪声带覆盖全部 `C1 − B0` 差距；未找到实现错误 |
| [uxo-sonar-regime-shift](uxo-sonar-regime-shift/README.md) | 声呐分档线阶段 0：Train1445（17 录音）/ Val1531（19 录音），纯声呐 `B0` 与相机教师 `Tcam`；含分档拆解与留证 |
| [sonar-core-label-budget](sonar-core-label-budget/README.md) | Val725 上纯声呐／光学 KD 的 AP50 在 210、315、420 张分别为 86.28／88.62%、87.94／88.30%、91.70／93.22%。两臂达到 90% 的最低实测档均为 420 张。[三档与损失拆分](sonar-core-label-budget/mechanisms/README.md) |
| [da-cmold-geom](da-cmold-geom/README.md) | 空间几何 G0–G2。G1 同卡三种子 Polar2 相对 ISO 的配对均差为 −0.13 mAP、−0.54 AP75、+2.90 AP90。G2 为 seed 0。 |
| [da-cmold-phase27](da-cmold-phase27/README.md) | DA-CMOLD 阶段 2.7（完整 3-seed `0/1/2`）：`DA-CMOLD-Lite` = 全冻结 `B0` + `DQE-v2` + `BayesianLogOddsGate`（`52,898` 参数，`57.5 FPS`），`d0 64.21 ± 0.42%`；3/3 单调与 OOD 零毒害；域内全谱与 `Rule-Fixed` 统计等价；含已完训模型的 `Test885` 一次记分（[test885_summary.json](da-cmold-phase27/test885_summary.json)，只登记不选择）与 `Val885` 录音簇 Bootstrap（[cluster_bootstrap_val885.json](da-cmold-phase27/cluster_bootstrap_val885.json)） |
| [da-cmold-phase26](da-cmold-phase26/README.md) | DA-CMOLD 阶段 2.6（完整 3-seed `0/1/2`）：`B1-warm`（`ep 15→25` 预热）+ 零背景泄露 `SGF`（`78.6K` 参数，`56.2–57.7 FPS`），3/3 种子 `DQE-v2` 单调与 OOD 零毒害（`ood_d5_veil` 止损 `+2.40/+4.02%`） |
| [da-cmold-phase25](da-cmold-phase25/README.md) | DA-CMOLD 阶段 2.5（seed 0）：全冻结 `B1-eq` + `DQE-v2` + `BoundedGlobalFiLM`（剪除 `TADF`），`M-Full-FiLM` 全谱/OOD 全面第一（`d0 66.62% / AP75 79.56% / dinf 66.13% / 56.8 FPS`） |
| [da-cmold-phase2](da-cmold-phase2/README.md) | DA-CMOLD 阶段 2（seed 0）：升级版 Z-score 路径 A 三配比对照（`B1-eq 66.13%`）、`T-Clear` / 2×2 归因学生与 3 档域外压力测试 |
| [da-cmold-phase1](da-cmold-phase1/README.md) | DA-CMOLD 阶段 1：6:2:2 同卡 `Bcam-deg`、`B0`、公平 `F-Rule` 与 `F-Learn-L2 / F-Learn-Full` 动态融合 7 档实测 |
| [da-cmold-phase0](da-cmold-phase0/README.md) | DA-CMOLD 阶段 0：6:2:2 相机教师过拟合/配方审计（P0-1）与 Val885 7 档物理浊度非深度学习规则调度基线（P0-3） |
| [sonar-teacher-cmold-2655](sonar-teacher-cmold-2655/README.md) | Train2655 / Val885 的 T/A/B/C、组合及机制对照，冻结 Test885 和 `110049` 录音留出 |
| [camera-teacher-train2655-val885](camera-teacher-train2655-val885/README.md) | 6:2:2 版相机教师，Train2655 / Val885，50 轮完成 |
| [cmold-topk-4787](cmold-topk-4787/README.md) | Train4787 / Val445，同卡纯声呐与 CMOLD 多候选蒸馏 |
| [recording-paper-scale](recording-paper-scale/README.md) | 论文规模 Train1800 的三种录音筛选，相机教师及声呐 A/B |
| [kd-camera-blur](kd-camera-blur/README.md) | C 组，相机单侧高斯模糊 KD，Train4787 / Val445 |
| [kd-clear](kd-clear/README.md) | B 组，清晰相机 YOLOX-M → 纯声呐 YOLOX-S，Train4787 / Val445 |
| [camera_scale_4787](../ARTIFACTS.md#workflow-local-artifacts) | 第 2 组，纯相机 S/M/L 规模对比，4,787 Train / Val445 |
| [sonar_s_baseline_4787](../ARTIFACTS.md#workflow-local-artifacts) | 第 1 组，纯声呐 YOLOX-S，4,787 Train / Val445，含论文参考表 |
| [cmhd50_camera_grenade_paired_4787](../ARTIFACTS.md#workflow-local-artifacts) | 相机 M，4,787 train，50 轮完成，当前评价采用 Val445 / Test608 |
| [cmhd50_camera_grenade_recordings_4661](../ARTIFACTS.md#workflow-local-artifacts) | 相机 M，4,661 train，50 轮及 Val535 / Test518 测评已完成 |
| [cmhd50_camera_grenade_sweep_fill](../ARTIFACTS.md#workflow-local-artifacts) | #74 燃烧弹扫拍补帧，4,490 train，Val535 / Test518 已完成 |
| [cmhd50_camera_flyby_expanded](../ARTIFACTS.md#workflow-local-artifacts) | 全量补帧版相机教师，3,282 train，50 轮已完成，含 583 Val / 1,609 Test 测评 |
| [cmhd50_camera_scene_stratified](../ARTIFACTS.md#workflow-local-artifacts) | 场景分层主集相机教师，1995 train / 249 val |
| [cmhd50_camera_m_teacher](../ARTIFACTS.md#workflow-local-artifacts) | 50 轮 camera-M 教师，535 张 val |
| [cmhd50_camera_light_affine](../ARTIFACTS.md#workflow-local-artifacts) | 50 轮 camera-M 轻量增广 B 组 |
| [compact_camera_m_teacher](../ARTIFACTS.md#workflow-local-artifacts) | 200 轮 camera-M 对照 |
| [compact_sonar_s_student](../ARTIFACTS.md#workflow-local-artifacts) | 200 轮 sonar-S，无蒸馏 |
| [cmhd50_camera_test518](../ARTIFACTS.md#workflow-local-artifacts) | 50 轮教师对当前 518 张的既有评价 |
| [compact_test518](../ARTIFACTS.md#workflow-local-artifacts) | 200 轮基线对同一 518 张的既有评价 |

[旧运行与审核产物](../ARTIFACTS.md#workflow-local-artifacts) 保留原名称、结果、失败/停止状态、配置、权重身份与日志。各数字的协议边界见 [结果登记](../experiment/results-2026-12-29.md)；旧结果不能改名套用新数据划分。整理未执行训练、推理或新测评。
