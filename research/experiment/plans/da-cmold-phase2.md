# DA-CMOLD 阶段 2 预登记协议（`da-cmold-phase2`：跨模态特权蒸馏与 2×2 科学归因）

- **立项日期**：2026-12-08
- **主计划依据**：[turbidity-aware-fusion-cmold-plan.md](turbidity-aware-fusion-cmold-plan.md) 阶段 2 · [论文参考手册 §六](../../paper/da_cmold_paper_notes.md)
- **前序结论依据**：[阶段 0 报告](../../runs/da-cmold-phase0/README.md) · [阶段 1 报告](../../runs/da-cmold-phase1/README.md)
- **输出根目录**：`runs/da-cmold-phase2/`（按 `seed-0/` 组织，预留 `seed-1/`、`seed-2/` 多种子扩展接口）
- **数据平台**：6:2:2 录音级双端配对（`DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/`），固定 `Train2655`（32 录音）训练、`Val885`（11 录音）全 7 档物理浊度谱及 3 档域外压力测试评价。**本阶段严禁读取或评价 `Test885`**。
- **硬件与复现环境**：本机单卡 `RTX 5060 Ti 16GB`（`/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python`，PyTorch 2.7.1+cu128，mmdet 3.3.0，FP32，seed 0 先行）；原研究目录 `/mnt/d/agent_workspace/水下/声呐目标检测` 严格保持只读。

---

## 1. 阶段 2 目标与带入修正（直接承接阶段 0 / 阶段 1 实证）

阶段 1 已证实：`DQE` 门控严格单调且纯偏色漂移仅 `0.0017`；`Global-FiLM` 打破融合惰性（`AP75` 从 `dinf 75.17%` 升至 `d0 76.76%`）；双流推理达 `57.9 FPS`。但同时查出三处必须在本阶段解决的问题：

1. **结构修正（决策头 `TADF` 改为纯类别保序残差 `TADF-ClsOnly`）**：
   - 阶段 1 中 `TADF` 同时改写了类别与空间 `objectness`，无空间坐标的相机全局证据扰动了相邻声呐高 IoU 框排序（`F-Learn-L2` 的 `d0 AP75` 降了 `1.51` 点）。
   - **本阶段修正**：保留 `DQE`（模块 1）与 `Global-FiLM`（模块 2），将模块 3 升级为 `OrderPreservingTADFHead`（`TADF-ClsOnly`）——**仅在门控 $g_{\text{cam}}$ 控制下修正类别 logits，严格原样输出声呐空间 `objectness`（逐元素差值精确为 `0.0`）**；同时取消阶段 1 造成 `dinf` 轻度漂移的像素级声呐散斑噪声（仅保留 `TADF-ClsOnly` 前的训练期声呐类别置信轻度衰减），确保干净声呐域零偏移。
2. **蒸馏去饱和修正（彻底放弃 $\tau=2$ 原始分类 KL）**：
   - 阶段 0 与阶段 1 均实测 `Bcam-M` 与 `Bcam-deg` 在 `Train2655` 上 $\tau=2$ 仍有 `99.59% / 99.63% >= 0.99`。
   - **本阶段改为双路径去饱和跨模态蒸馏**：
     - **路径 A（声呐支路保底蒸馏，抬高定位 `AP75` 与极浑水 `dinf` 基准）**：使用冻结清晰相机教师 `Bcam-M`（永远看 `d0` 清晰图），在 `objectness >= 0.10` 的按置信排序配对格点上执行 **CMOLD Objectness 排序 MSE（权重 `0.5`）+ Logit Standardization Z-score 软分类 KL（Sun et al., CVPR 2024，$\tau_z = 2.0$，权重 `0.05`，即有效系数 `0.05 * 2^2 = 0.20`）**。逐候选将教师与学生 3 类 logits 各自标准化为零均值、单位方差后再做 softmax KL，彻底消除 `top1-top2 ≈ 15.5` 导致的 one-hot 塌缩与梯度爆炸。
     - **路径 B（清晰融合教师 → 退化双模态学生的中间特征特权蒸馏，抬高 `d0–d4`）**：构建并冻结永远看 `d0` 清晰图 + 声呐的双模态教师，在融合后的 3 层多尺度颈部特征（`P3/P4/P5`，`[B, 128, H_l, W_l]`）上做**有效声呐区域掩码（排除 71% 右下补边）+ 教师前景 objectness 加权的连续特征对齐（MSE + 0.5 × 余弦距离）**，并辅以轻量融合头 Z-score 软分类校准（权重 `0.10`），完全绕开 softmax 饱和。
3. **2×2 严谨归因与域外压力测试**：
   - 在完全相同的学生结构、起点与训练日程下，剥离**纯蒸馏框架/同浊度正则收益（`M-Cap`）**、**纯 `d0` 清水视角特权收益（`M-Priv`）**以及**大容量清晰教师 `T-Clear` + 路径 A 声呐保底蒸馏联合收益（`M-Full`）**；
   - 零额外训练补充 3 档**域外极浑浊 / 海洋雪噪点 / 重度污损模糊压力测试**，直面阶段 1 合成 `d4` 上 `Bcam-deg` 未崩盘的局限，直观对比 `Rule-Fixed / Rule-Hard / Rule-IQM / Rule-DCP` 与 `M-Full` 的动态止损能力。

---

## 2. 严格复用的冻结权重（本阶段不重训）

所有复用权重在代码加载时强制核验 SHA-256 指纹：

| 权重角色 | 路径 | 已验证指标（`Val885`） | SHA-256 前缀 |
|---|---|---|---|
| 同卡纯声呐基线 `B0` | `runs/da-cmold-phase1/b0-sonar/raw_epoch_50.pth` | mAP `63.53%` / AP50 `97.06%` / AP75 `76.04%` | `2c4fb40c` |
| 同卡退化增强纯相机 `Bcam-deg` (9M) | `runs/da-cmold-phase1/bcam-deg/raw_epoch_50.pth` | `d0 88.67% → d3 87.97% → d4 87.89% → cast 88.41%` | `8ed6f7c3` |
| 冻结 6:2:2 清晰相机教师 `Bcam-M` (25M) | `runs/camera-teacher-train2655-val885/train/raw_epoch_50.pth` | `d0 89.53%` / AP50 `100.00%` | `4754fc17` |
| COCO-S 骨干/颈部预训练起点 | `runs/recording-repartition-5890/assets/yolox_s_coco.pth` | 用于 `B1` 与 `B0` 严格同起点对比 | `4592a793` |

---

## 3. 实验臂对照矩阵与唯一改动（同卡 RTX 5060 Ti，seed 0 先行）

所有纯声呐单流训练严格沿用阶段 1 `B0` 配方（COCO-S 骨干/颈部起点、3 类头随机初始化、640×640 等比右下补 114、BGR 0–255、`SonarMirror` 确定性水平翻转 `p=0.5`、SGD `lr=0.00125 → 0.0000625` 余弦、batch 8、50 轮 / 16,600 步、固定末轮 `actual raw`）。

所有双流融合臂统一采用**同一声呐起点（`B1`）+ 同一学生光学支路（冻结 `Bcam-deg`，仅 `T-Clear` 教师使用冻结 `Bcam-M`）+ 同一 20 轮日程（6,640 步，AdamW，融合模块 `lr=1e-3`、声呐 neck/head `lr=1e-4`、声呐 backbone 冻结、余弦退火至 `0.05×`、`grad_clip=10.0`、无像素级声呐散斑噪声、可靠相机档 `p=0.30` 声呐分类轻度衰减）**，固定末轮 `actual raw` 评测。

| 臂名 | 输出目录（`runs/da-cmold-phase2/seed-0/`） | 教师与输入设置 | 相对参照臂的唯一改动 | 回答的科学问题 |
|---|---|---|---|---|
| **`B0`** | （直接复用阶段 1） | 无 | 单模态下界基准（`63.53%`） | 纯声呐无蒸馏基线 |
| **`B1-obj`** | `b1-obj/` | 冻结 `Bcam-M(d0)` | 在 `B0` 完全相同起点与日程上，仅加路径 A 纯 Objectness 排序 MSE（`alpha_obj=0.5, beta_cls=0.0`） | 声呐定位蒸馏锚点对照（纯 Objectness 上界） |
| **`B1-light`** | `b1-light/` | 冻结 `Bcam-M(d0)` | 固定 `alpha_obj=0.5, tau_z=2.0`，叠加轻量 Z-score 软分类 KL（`beta_cls=0.05`，有效系数 `0.20`） | 重 Objectness + 轻去饱和软分类配比 |
| **`B1-eq`** | `b1-eq/` | 冻结 `Bcam-M(d0)` | 固定 `alpha_obj=0.5, tau_z=2.0`，叠加均衡 Z-score 软分类 KL（`beta_cls=0.25`，有效系数 `1.00`） | Objectness 与 Z-score 软分类均衡配比 |
| **`B1*`（胜出起点）** | 从以上 3 臂择优冻结 | 选 `Val885` 综合最优且过闸门 1 的 `B1` 权重与对应 `beta_cls` | 主判据 `mAP`（平局看 `AP75`，约束 `AP50 >= 96.0%`）；全程不读 `Test885` | 作为下游 `T-Clear` 与全部双流融合臂的统一声呐起点 |
| **`T-Clear`** | `t-clear/` | —（训练并冻结） | `B1*` 声呐 + 冻结 `Bcam-M`(25M) + `Global-FiLM(192→128)` + `TADF-ClsOnly`，**永远看 `d0` 清晰图（$g_{\text{cam}} \equiv 1$）**，20 轮 | 提供大容量清晰双模态特权特征源 |
| **`F-Learn-v2`**<br>（兼同容量教师 `T-SameCap`） | `f-learn-v2/` | 无路径 B（训练后冻结供 2×2 使用） | `B1*` 声呐 + 冻结 `Bcam-deg`(9M) + `DQE` + `Global-FiLM(128→128)` + **`TADF-ClsOnly`**，在 `d0–d4, dinf, cast` 上无蒸馏训练 20 轮 | ① 验证阶段 2 纯类别保序 `TADF-ClsOnly` 与 `B1*` 起点相对阶段 1 的改进；② 冻结后作为 `M-Cap / M-Priv` 的**完全同容量教师** |
| **`M-Cap`** | `m-cap/` | 冻结 `T-SameCap`，输入**与学生相同的退化图 $\mathcal{T}_s(I_c)$** | 在 `F-Learn-v2` 基础上，**仅增加路径 B 特征与校准响应蒸馏**（教师与学生看相同浑浊度） | **2×2 归因（同浊度蒸馏正则）**：`M-Cap − F-Learn-v2` 剥离纯蒸馏框架收益（零清水特权） |
| **`M-Priv`** | `m-priv/` | 冻结 `T-SameCap`，输入**永远为 `d0` 清水图 $I_c^{(d0)}$** | 相对 `M-Cap`，**唯一改动是把同一同容量教师的输入从 $\mathcal{T}_s(I_c)$ 切换为 `d0` 清水图** | **2×2 归因（纯清水特权）**：`M-Priv − M-Cap` 精确剥离纯清水视角特权净收益（零容量混杂） |
| **`M-Full`（DA-CMOLD）** | `m-full/` | 冻结 `T-Clear(d0)` + 冻结 `Bcam-M(d0)` | 在 `M-Priv` 基础上，升级为**大容量清晰融合教师 `T-Clear(d0)` 路径 B 特权蒸馏 + 路径 A 声呐 `g_cam=0` 保底蒸馏（沿用胜出 `B1*` 的 `beta_cls`）**（+ 轻度纯声呐检测锚定）+ `DQE` 单调/偏色不变正则 | 完整 DA-CMOLD 能否在 `d0–dinf` 全谱领先，且 `dinf` 守住或超过 `B1*`？ |
| **`F-Rule-B1` 与域外压力测试** | `stress-test/` | 零训练，推理期对比 | 将 `Rule-Fixed (α=0.25/0.60)`、`Rule-Hard`、`Rule-IQM`、`Rule-DCP` 接到同 `B1* + Bcam-deg` 上，与 `M-Full` 同台测标准 7 档 + 3 档域外极浑浊/噪点压力测试 | 验证相机真正失效误报时 `DQE` 动态降权相对固定权重与手工规则的止损价值 |

### 3.1 域外极浑浊 / 噪声失真压力测试预登记定义（零额外训练，固定 `seed=0`）

全部基于 `Val885` 确定性生成（`BGR -> RGB -> 物理退化 -> BGR`），参数严格在查看任何结果前冻结：

1. **`ood_d5_veil`（域外极重浑浊散射）**：沿用 `camera_degradation.py` 物理公式并外推至训练谱 `d4` 之外：`range_m=3.0`、`c_light=0.45`、`beta_k=0.30`（`beta = 0.30 * [4.0, 1.6, 0.8]`）、`veil_a=1.00`、`sigma_blur=8.0`（相对抖动 `±8%`，按 `sample_id` 确定性采样）。
2. **`ood_marine_snow`（重浑浊 + 强浮游颗粒/高感光传感器噪点）**：在 `d4` 基础上叠加零均值高斯传感器噪声（`std=35.0`）以及 2.0% 随机亮斑（模拟水下高增益浮游微粒散射 / marine snow），专门检验基于拉普拉斯方差与 Sobel 梯度的手工规则（`Rule-Hard / Rule-IQM`）是否被高频噪点欺骗。
3. **`ood_mud_occlude`（极端浑水 + 镜头污损重散焦）**：强暗雾化（固定低透射 `t=(0.04, 0.08, 0.10)`、暗泥色背景光 `A=(0.14, 0.18, 0.16)`）+ 重度散焦模糊（`sigma=14.0`）+ 随机中心偏置暗斑遮挡，用于测试“非全黑（`img.max() > 0`）但视觉信息几乎耗尽”时 `DQE` 的自主降权能力。

---

## 4. 前置工程闸门（`selftest`，正式训练前必过）

运行 `/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B tools/baselines/da_cmold_phase2.py selftest`，全部 4 项断言必须通过并写入 `runs/da-cmold-phase2/selftest.json`：

1. **零毒害硬门（`< 1e-6`）**：向 `film` 与 `tadf` 输出层注入随机非零权重后，验证学生模型在 `dinf`（全零图像）与 `camera_valid=False`（非零图像）下与纯声呐分支的 `cls / bbox / obj` 最大绝对误差均 `< 1e-6`，且 `gate == 0.0`。
2. **`TADF-ClsOnly` 纯类别保序断言**：在 `g_cam > 0` 且 `tadf.out_conv` 为随机非零权重时，验证 `fused_cls` 确实发生变化（`diff > 0`），而 **`fused_obj` 与 `son_obj` 最大绝对误差精确等于 `0.0`**。
3. **去饱和与双路径梯度实测**：在真实 6:2:2 批次上验证：
   - `Bcam-M` 严格加载（`strict=True`）后，Z-score 软目标在真实前景候选上**完全去饱和**（`frac_ge_099 < 0.05`，归一化熵 `> 0.50`）；
   - 路径 A（`loss_kd_obj`、`loss_kd_cls_zscore`）与路径 B（`loss_feat_mse`、`loss_feat_cos`、`loss_resp_cls`）均**有限且严格大于 0**；
   - 学生全部可训模块（`DQE`、`Global-FiLM`、`TADF-ClsOnly`、`sonar.neck`、`sonar.bbox_head`）梯度均有限且非零。
4. **教师严格冻结断言**：执行一步真实优化器更新（`opt.step()`）后，验证冻结的 `Bcam-M`、`Bcam-deg`、`T-Clear`、`T-SameCap` 全部参数 `grad is None` 且权重逐位无变化（`max_param_delta == 0.0`）。

---

## 5. 定量判定标准与停止/分支条件（基于 `Val885`，严禁读取 `Test885`）

1. **闸门 1（路径 A 声呐保底与 `obj / cls` 配比择优闸门：`B1-obj / B1-light / B1-eq` vs `B0`）**：
   - 在固定 `alpha_obj = 0.5, tau_z = 2.0` 下，独立训练并登记 `B1-obj (beta_cls=0.0)`、`B1-light (beta_cls=0.05)`、`B1-eq (beta_cls=0.25)` 三臂在 `Val885` 上的 `mAP / AP50 / AP75`（各自独立目录 `b1-obj/、b1-light/、b1-eq/` 与独立 `status.json`，互不覆盖）；
   - 过门条件：至少一臂满足 `mAP >= B0 + 0.5`（`>= 64.03%`）或 `AP75 >= B0 + 1.5`（`>= 77.54%`），且 `AP50 >= 96.0%`；
   - **择优冻结规则**：在通过闸门 1 的臂中，选取 `Val885 mAP` 最高（若差 `< 0.10` 点则优先 `AP75` 更高者）的一臂记为 `B1*`，将其权重与对应 `beta_cls` 统一冻结为下游 `T-Clear`、`F-Learn-v2 / T-SameCap`、`M-Cap`、`M-Priv`、`M-Full` 及 `F-Rule-B1` 的唯一声呐起点。
   - **停止条件**：若三臂均未能超过 `B0`（或 `AP50 < 95.0%`），立即停止并排查路径 A 匹配/学习率，不盲目进入下游融合臂。
2. **闸门 2（`DQE` 与极浑水零毒害闸门）**：
   - `M-Full`（以及 `F-Learn-v2 / M-Cap / M-Priv`）的 `g_cam` 在 `d0 > d1 > d2 > d3 > d4 > dinf = 0.0` 严格单调递减，且纯偏色漂移 `|g_cam(cast) - g_cam(d0)| < 0.15`；
   - `M-Full` 在 `dinf` 端点不低于 `B1` 超过 `0.5` 个百分点，且显著高于 `B0`（`63.53%`）。
3. **闸门 3（全谱性能与 2×2 诚实归因）**：
   - 比较 `M-Full` 与 `B0`、`B1`、`F-Rule-B1`、`F-Learn-v2`、`M-Cap`、`M-Priv` 在 `avg(d0:dinf)`、`avg(d1:d3)`、各档 `mAP / AP50 / AP75` 及延迟（FPS）上的实测表现；
   - **诚实归因原则**：严格报告 `M-Cap − F-Learn-v2`（同浊度蒸馏正则）、`M-Priv − M-Cap`（纯清水特权）与 `M-Full − M-Priv`（大容量教师 + 路径 A 保底）的实际数值；若某项为负或小于 `0.2` 点，如实记录边界、不夸大归因。
4. **闸门 4（域外压力测试止损验证）**：
   - 核验 3 档 OOD 压力下 `Bcam-deg` 确实发生明显退化/错类；比较 `M-Full` 与 `Rule-Fixed / Rule-Hard / Rule-IQM / Rule-DCP` 的掉点幅度与 `g_cam` 响应，量化 `DQE` 动态降权的止损价值。
5. **多种子扩展触发条件**：
   - 待 `seed 0` 全部 6 臂 + 压力测试跑通并验收通过后，再按同一代码与配置将核心臂（`B0`、`B1`、`F-Learn-v2`、`M-Full`）扩展至 `seed 1, 2`，汇总 `均值 ± 标准差`。
