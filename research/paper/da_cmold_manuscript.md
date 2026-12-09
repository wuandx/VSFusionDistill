# 面向水下变浊度环境的声光动态融合与跨模态特权蒸馏（DA-CMOLD）：阶段 0–2.5 实验报告与未决问题

> **文稿状态**：2026-12-09 内部工作稿（论文体例，未投稿，会议/期刊与截止日期尚未指定）。
> **读数边界**：全部读数来自 6:2:2 录音级划分的 `Train2655 / Val885`；**阶段 0–2.5 全程未读取、未评价 `Test885`**。结论按证据强度表述，论文未披露的内容一律标注“未知”或“我方选择”。
> **姊妹文档**：[`da_cmold_paper_notes.md`](da_cmold_paper_notes.md)（逐阶段写作手册，面向 seed 0）、[`dataset.md`](dataset.md)（数据集小节）。本文在其基础上**纳入 seed 1 复核与阶段 2.6 进行中状态**，并把此前“seed 0 全面第一”的表述降级（见 §6、§7）。

---

## 摘要

水下未爆弹药（UXO）检测常同时搭载光学相机与前视成像声呐。相机在清水中类别判别准确，但在浑浊水体中会**自信地输出错误类别**；声呐不受浊度影响，但分辨率低、边界模糊。已有跨模态蒸馏方法（CMOLD、CMHD）训练时借助相机、推理时只用声呐；已有声光融合方法多只在清水下评测，且缺少“相机失效时不毒害声呐”的保证。

我们研究 **DA-CMOLD**：推理时同时输入声呐与（可能退化的）相机，由轻量**退化质量估计器（`DQE-v2`）**输出相机可信度 $g_{\text{eff}}$，经**有界全局特征调制（`BoundedGlobalFiLM`）**把相机语义注入全冻结的声呐检测器；声呐支路用**去饱和的 Z-score CMOLD（路径 A）**训练，并用**清晰融合教师→退化学生的特权蒸馏（路径 B）**补充。在 6:2:2 录音级划分上（`Train2655 / Val885`，7 档确定性退化 + 纯偏色负对照 + 3 档域外压力测试），主要发现如下。

1. **门控本身可靠且可复现**：`DQE-v2` 在 2 个 seed 上 7 档均严格单调，纯偏色漂移 0.07–0.75 个百分点（门控值 ×100），`dinf`（相机全黑）与 3 档域外失效下输出与纯声呐精确一致（误差 0.00），并在 `ood_marine_snow` 上免疫所有手工规则被骗至 `w=1.0` 的噪点。
2. **seed 0 的涨点没有跨 seed 复现**：seed 0 上 `M-Full-FiLM` 达 `d0 66.62% / AP75 79.56%`（相对同卡 `B0` +3.09 / +3.52）；但 seed 1 上 `B1-eq` 跌至 `58.43%`（`B0` 为 `64.17%`），`B1-eq − B0` 两 seed 为 +2.60、−5.73，**强教师闸门在 seed 1 失败**（`T-Clear-FiLM d0 − B1-eq = −0.76`）。
3. **融合与特权蒸馏的净增量在当前数据上小到测不出**：冻结底座后 `M-Full − F-Learn` 的 `d0 mAP` 差为 +0.05 / +0.02，全谱差为 +0.02 / −0.03；seed 1 上 `Rule-Fixed`（后处理手工规则）反超学习式融合。

据此我们把问题定位为：**路径 A 对随机种子敏感**，其次是**全局 FiLM 不能校正类别**以及**验证集小、判据噪声大**；并给出阶段 2.6（定位预热 + 零背景泄露前景语义融合）与几何方向（各向异性方位保真输入、前景几何引导融合）两条可检验的解决路线。

**关键词**：水下目标检测；前视声呐；声光融合；跨模态蒸馏；退化感知；UXO；YOLOX

---

## 1 引言

### 1.1 问题与动机

AUV/ROV 搜寻水下 UXO 时，光学相机与前视多波束声呐形成天然互补：

- **相机**：清水下纹理丰富，类别判别准；浑浊时性能断崖下降，并可能高置信度误报类别。本工作区在 `Val885` 上实测：清水训练的 YOLOX-M 相机在 `d3`（重浑）崩至 `16.07%` mAP，同时仍输出 278 帧高分错类（§5.1）。
- **声呐**：与浊度无关，但像素分辨率低；在同一 `Val885` 上纯声呐 YOLOX-S（`B0`）为 `63.53% / 97.06% / 76.04%`（mAP / AP50 / AP75，seed 0），其中 AP50 已接近饱和，剩余误差主要在高 IoU 定位。

### 1.2 现有方法的三个缺口

| 路线 | 代表 | 缺口 |
|---|---|---|
| 训练时借助相机、推理只用声呐 | CMOLD [1]、CMHD [2] | 推理时丢弃相机，清水/轻浑下浪费视觉线索 |
| 推理时声光双输入 | UAMFDet、RSFusionDet [8]、本组早期 `CrossAttnFusion` | 多在清水下评测；未处理浊度连续变化与相机失效时的互毒害；本组早期跨注意力融合出现“融合惰性”（水清/水黑输出差 ≤ 0.001）并拖低声呐 AP50（`24.54% → 17.00%`，E11 双 seed 均值，仓库历史记录） |
| 手工规则调权 | Sonar-MASt3R [9]、VIA-SLAM、AOMFDM、暗通道先验 [10] | 阈值需人工整定，易把无害偏色误判为浑浊；逐帧波动权重会扭曲全集置信排序 |

> 证据层级说明：上表前两行对文献的概括来自本工作区 `related_work/` 的阅读笔记；CMOLD 未公开测试集构成，**不等于**采用帧级随机划分，本文不作此推断。

### 1.3 本文贡献（按证据强度排序）

1. **去饱和的纯声呐蒸馏（路径 A）与失败边界**：证实 6:2:2 相机教师在 $\tau=2$ 下分类分布仍近 one-hot（Train2655 上 99.59% 格点 $\ge 0.99$），改用 Logit 标准化 Z-score KL 后，seed 0 随 `beta_cls` 严格单调涨分；**但 seed 1 出现 −5.73 点塌陷**，该贡献目前只能写成“单 seed 现象 + 已识别的不稳定性”。
2. **物理诚实门控 `DQE-v2` + 数学零毒害结构**：`dinf` / `camera_valid=False` / `max_obj≤0.05` 时精确旁路，2 seed 复现。
3. **实证剪枝**：零训练反事实拆解证明决策级头 `TADF` 破坏 YOLOX 的 $\sigma(\text{obj})\sigma(\text{cls})$ 排序，剪除后 `T-Clear` 由 `64.61%` 升至 `66.82%`（seed 0）。
4. **负面结果的完整登记**：2×2 归因中特权蒸馏增量 ≈ 0；seed 1 闸门失败；阶段 2 微调洗掉底座泛化等，均保留可审计证据。

---

## 2 相关工作

| 主题 | 工作 | 本文如何使用（来源标注） |
|---|---|---|
| 检测骨架 | YOLOX [5]，OpenMMLab MMDetection/MMEngine [6] | 声呐/相机支路均为 YOLOX-S（≈9M 参数）；清晰相机教师为 YOLOX-M（≈25M）。COCO 预训练仅加载 `backbone.`/`neck.`，3 类检测头随机初始化（**直接复用**） |
| 跨模态蒸馏 | CMOLD（IEEE Access 2026）[1]；CMHD（Sensors 2026）[2] | 本文路径 A 的出发点：objectness 排序配对 Top-$K$ 蒸馏。CMOLD 的测试集构成**论文未披露** |
| 蒸馏去饱和 | Logit Standardization（CVPR 2024）[7] | 路径 A 的分类项由 $\tau=2$ KL 换为 Z-score KL（**借鉴思想**） |
| 融合教师→学生 | CRKD、FDS [4]（引用来自本工作区笔记，**未重核原文**） | 路径 B 特权蒸馏的动机（**借鉴思想**） |
| 特征调制 | FiLM [11] | `BoundedGlobalFiLM`（**借鉴思想，有界残差版本为我方设计**） |
| 声光融合 | UAMFDet [4]、RSFusionDet [8]（arXiv 2608.25367：1,415 对验证集上纯声呐 DINO 47.2 → 48.3 / 48.6 AP；YOLOX-L 加二模块 43.0 → 44.3 AP） | 涨点量级参照：**+1.0 ~ +1.5 AP**；数据、检测器、留出协议均与本文不同，**不可直接比较** |
| 手工规则对手 | Sonar-MASt3R [9]、VIA-SLAM、AOMFDM、DCP [10] | `F-Rule` 四条规则（`Fixed/Hard/IQM/DCP`）为我方移植，不是各原文的原始实现 |
| 数据 | UXO 声光数据集 [3] | 配对来源 |

---

## 3 方法

![图 2 声光视角差异与 DA-CMOLD 总体框架](figures/fig2_geometry_and_pipeline.png)

*图 2：相机为平视（纵轴高度），前视声呐为俯视（纵轴距离、横轴方位），无像素级对应，因此不做像素硬贴，只用全局调制与门控。*

### 3.1 总体结构（阶段 2.5 定型）

推理期输入：声呐图 $I_s$、相机图 $I_c$（可退化、可缺失）。

$$\tilde F_s = F_s \odot \big(1 + 0.25\, g_{\text{eff}} \tanh(\Delta\gamma)\big) + 0.25\, g_{\text{eff}} \tanh(\Delta\beta), \qquad g_{\text{eff}} = g_{\text{vis}}\cdot g_{\text{conf}}\cdot \mathbb{I}[\text{camera\_valid}\wedge \max I_c>10^{-6}]$$

$$g_{\text{conf}}=\text{clamp}\!\Big(\frac{\text{max\_obj}-0.05}{0.20},0,1\Big)$$

其中 $\Delta\gamma,\Delta\beta$ 由相机颈部特征的全局池化（GAP/GMP）经 `BoundedGlobalFiLM` 产生，$g_{\text{vis}}$ 由 `DQE-v2` 预测。声呐 `backbone+neck+bbox_head` 与相机前端全部冻结并锁 `eval()`，可训练部分仅 **25.07 万参数**。$g_{\text{eff}}=0$ 时输出与纯声呐检测器逐位相同（误差 `0.000000`），所以 `dinf` 读数在构造上恒等于底座读数。

### 3.2 模块说明

| 模块 | 作用 | 来源 |
|---|---|---|
| `DQE-v2`（退化质量估计器） | 联合相机颈部 GAP/GMP 特征、6 维灰度/暗通道/色散统计、检测头置信与熵摘要，输出 $g_{\text{vis}}\in[0,1]$；训练期有 8% 通用噪声/重模糊负样本（`std∈[25,60]`，`σ∈[6,12]`）监督 $g_{\text{vis}}\to0$，并带“纯偏色应与 `d0` 同权”的不变性约束 | 我方设计；统计量借鉴暗通道先验 [10] |
| `BoundedGlobalFiLM` | 空间无关的全局仿射调制，残差有界 0.25，附 L2 正则 `0.01·mean(Δγ²+Δβ²)` | FiLM [11] + 我方有界化 |
| 路径 A（声呐保底蒸馏） | $\mathcal L_{\text{obj}}$（objectness 排序 MSE，`alpha_obj=0.5`）+ Z-score 软分类 KL（`beta_cls=0.25`，`tau_z=2.0`），教师为冻结清晰 `Bcam-M(d0)` | CMOLD [1] + Logit Standardization [7] |
| 路径 B（特权蒸馏） | 清晰融合教师 `T-Clear-FiLM` → 退化学生，在融合后的 3 层颈部特征上做有效区掩码 MSE + 余弦对齐 | 我方组合 |
| ~~`TADF`（决策级类别残差头）~~ | **阶段 2.5 已剪除**（§5.4） | 我方设计，已被证伪 |

### 3.3 阶段 2.6 方案（**进行中，尚无读数**）

针对 seed 1 暴露的两个根因（§7），[`da-cmold-phase26.md`](../experiment/plans/da-cmold-phase26.md) 预登记：

1. **`B1-warm`**：路径 A 配比不变，`--kd-warmup-start 15 --kd-warmup-end 25`（1–15 轮纯检测，16–25 轮 KD 权重线性升到 1，26–50 轮满权重）。
2. **`SGF`**：`DQE-v2` + `SemanticFiLM`（条件输入仅为 7 维前景语义向量，**零背景像素特征**，约 25K 参数）+ `ConvexClsGate`（$p_{\text{fused}}=(1-\lambda)p_s+\lambda p_{\text{cam}}$，$\lambda=0.40\,\sigma(\theta_\alpha)\,g_{\text{eff}}\,\mathbb I[\text{max\_obj}>0.05]$，不动 `son_obj`）。

阶段 2.6 `selftest` 5 项断言已通过（背景扰动下 `SemanticFiLM` 与 `ConvexClsGate` 输出变化 `0.0`、`ConvexClsGate` 激活时 `cls` 改变 5.62 而 `obj` 改变 `0.0`、冻结参数变动 `0.0`）；**正式训练结果尚未产生**（§8）。

---

## 4 实验设置

### 4.1 数据集与划分

基于公开 UXO 声光数据集 [3] 的配对子集（航弹 `100lbs_aircraft_bomb`、迫击炮弹 `mortar_shell`、燃烧弹 `incindiary_grenade`，三类）。声呐框与相机框的构建流程见 [`dataset.md`](dataset.md)。本文的 **6:2:2 录音级划分**共 56 条录音、4,425 对：

| 划分 | 对数 | 录音数 | 用途 |
|---|---:|---:|---|
| `Train2655` | 2,655 | 32 | 训练 |
| `Val885` | 885 | 11 | 全部方法比较、闸门判定、消融（**与训练录音互斥**） |
| `Test885` | 885 | 13 | **本文所有读数均未使用**；按 2026-12-07 规则，训练完成并定型的模型只记一次分并登记，不用于选方法 |

> 局限：`Val885` 只有 11 条录音，且同时承担选择与报告职责；声呐框来自候选框 + 视觉语言模型审阅的流程（见 `dataset.md`），6:2:2 版本的逐帧标注血缘本文未重新核验。

### 4.2 退化协议（确定性）

复用原研究仓库只读算子 `camera_degradation.py`（`BGR→RGB→物理退化→BGR`），按 `(sample_id, level, seed=0)` 对 `Val885` 生成输入，所有方法逐像素一致。物理模型为光衰减 + 波长选择性红光吸收 + 后向散射雾化 $I=J\,t_s+A_s(1-t_s)$ + 高斯模糊。

| 档位 | 含义 |
|---|---|
| `d0` / `d1` / `d2` / `d3` / `d4` | 清水 / 轻 / 中 / 重 / 极重浑浊 |
| `dinf` | 相机全黑（失效） |
| `cast` | 纯偏色负对照：改变 RGB 通道增益，灰度亮度与清晰度保持不变，用于检验门控是否把无害偏色当成浑浊 |
| `ood_d5_veil` / `ood_marine_snow` / `ood_mud_occlude` | 域外压力测试：外推极浑浊散射 / `d4`+高感光噪点（std=35）+2% 亮斑 / 暗泥雾化+重散焦（σ=14）+暗斑遮挡；**训练期不窥探这些参数** |

![图 1 7 档物理浑浊退化谱与纯偏色对照](figures/fig1_turbidity_spectrum.png)

*图 1：三类目标在 `Val885` 的配对图像，左为声呐，右依次为 `d0→d4→dinf→cast`。*

> 注意：`d0–d4` 是**合成**退化，不是真实浑水。真实 ~30 NTU 水池实拍验证尚未做（§8）。

### 4.3 基线与对照

| 名称 | 说明 |
|---|---|
| `B0` | 纯声呐 YOLOX-S（含 `SonarMirror` 水平翻转 p=0.5），50 轮 |
| `B1-obj / B1-light / B1-eq` | 路径 A 纯声呐蒸馏，`beta_cls ∈ {0, 0.05, 0.25}` |
| `Bcam-M` | 清水相机 YOLOX-M（25M），教师来源，`Val885 d0` 为 `89.53% / 100.00% / 98.77%` |
| `Bcam-deg` | 退化增强相机 YOLOX-S（9M），训练按 `d0 20%/d1 15%/d2 20%/d3 20%/d4 10%/cast 15%` 确定性采样 |
| `F-Rule`（`Fixed / Hard / IQM / DCP`） | 零训练手工规则，后处理按相机 Top-1 类别调整声呐候选框得分（`Rule-Fixed` α=0.25，另测 α=0.60） |
| `F-Learn-*` | 无蒸馏的学习式融合（冻结声呐 + `DQE` + 调制/决策头） |
| `M-Cap / M-Priv / M-Full` | 2×2 归因：`M-Cap` 为同浊度同容量教师的路径 B，`M-Priv` 为 `d0` 清晰同容量教师，`M-Full` 为 25M `T-Clear` 路径 B + 融合头路径 A |

### 4.4 实现与训练

- 硬件：本机单卡 RTX 5060 Ti 16GB，FP32；固定**末轮** `actual raw` 权重评测。
- 输入：640×640 等比缩放，右/下补灰 114，BGR 0–255；声呐支路 batch 8。
- 声呐/相机基座：SGD（`lr 1.25e-3 → 6.25e-5` 余弦，momentum 0.9，Nesterov，wd 5e-4，norm/bias 不衰减，梯度裁剪 35），50 轮 = 16,600 步，COCO-S/M 初始化。
- 融合头（阶段 2.5）：`AdamW(lr=3e-4, wd=1e-3)`，20 轮，声呐与相机前端全冻结。阶段 2 曾放开 `sonar.neck/head` 用 `AdamW(1e-4)`，结果见 §5.3。
- 共享冻结权重：`COCO-S (4592a793…)`、`Bcam-M (4754fc17…)`、`Bcam-deg (8ed6f7c3…)`；每个新 seed 重新训练 `B0 / B1-eq / T-Clear / F-Learn / M-Full`，**不跨 seed 混用权重**。
- 代码：[`da_cmold_phase25.py`](../tools/baselines/da_cmold_phase25.py)（复用 `da_cmold_models.py`、`da_cmold_phase2.py`）。

### 4.5 指标与读数口径

COCO `mAP@[.5:.95]`、AP50、AP75、AR@100，**pooled COCOeval**（非逐录音均值）；样本标准差取 `ddof=1`（`ddof=0` 同时存档）。多 seed 汇总只在“同一阶段、同一协议、同一 split”内进行；`blob`/`all`、`val`/`val_id`、逐录音均值与 pooled 不拼接。

**证据层级**（沿用项目规矩）：论文原文 / 原始产物复算 / 仓库历史记录 / 推断。本文数值来自 `runs/da-cmold-*/README.md` 与 `multiseed_summary.json` 等**仓库产物**；配对差值由 `multiseed_summary.json` 中的逐 seed 值核算。本文**未重新运行** COCOeval。

---

## 5 实验与结果

### 5.1 阶段 0：教师饱和与手工规则的互毒害（零训练）

![图 3 阶段 0 诊断：教师饱和与 d3 互毒害](figures/fig3_phase0_diagnostics.png)

1. **教师近 one-hot**：6:2:2 清晰相机教师在全部 2,655 张训练图上 mAP `99.67%`、AP50 `100.00%`，$\tau=2$ 下候选格点最大类概率均值 `0.99877`（99.59% 格点 $\ge 0.99$，归一化熵 `0.00866`）。在未见的 `Val885` 上也有 77.9–82.1% 的格点 $\ge 0.99$。旧 $\tau=2$ 分类 KL 因此几乎没有“暗知识”。
2. **互毒害**（早期声呐 A，`B0=58.88%`，**与后续同卡 `B0=63.53%` 不是同一模型，不可拼接**）：清水相机在 `d3` 仅 `16.07%` 但仍报 278 帧错类，`Rule-Fixed` 掉到 `56.49%`（−2.39）；`Rule-DCP` 在 `d3` 权重虚高 0.77；最优的 `Rule-IQM` 在 `d3` 仍残留 −0.55。纯偏色 `cast` 下清水相机仍错 161 帧。
3. 固定声呐 A 候选的纯后融合 Oracle 上界为 `59.88%`（+1.00）。

### 5.2 阶段 1：退化增强相机与学习式门控活性（seed 0）

![图 4 阶段 1 三联核心结果](figures/fig4_phase1_results.png)

**表 1：`Bcam-deg`（9M）vs 清水 `Bcam-M`（25M），`Val885`，mAP / 错类帧**

| 档位 | `Bcam-M` | `Bcam-deg` |
|---|---:|---:|
| `d0` | 89.53 / 2 | 88.67 / 17 |
| `d2` | 81.62 / 78 | 88.43 / 7 |
| **`d3`** | **16.07 / 278** | **87.97 / 4** |
| **`d4`** | **0.00 / 0** | **87.89 / 5** |
| `dinf` | 0.00 | 0.00 |
| `cast` | 84.06 / 161 | 88.41 / 15 |

**表 2：阶段 1 学习式融合（冻结 `B0=63.53%`，seed 0）**

| 方法 | `d0` | `dinf` | `d0 AP75 / dinf AP75` | 全谱均值 | 速度 |
|---|---:|---:|---:|---:|---:|
| `B0` | 63.53 | 63.53 | 76.04 / 76.04 | 63.53 | 单流 |
| `Rule-Fixed`（最佳规则） | 63.64 | 63.53 | — | 63.66 | — |
| `F-Learn-L2`（DQE+TADF） | 63.37 | 63.53 | 74.53 / 76.04 | 63.50 | 56.6 FPS |
| `F-Learn-Full`（+Global-FiLM） | 63.56 | 63.22 | 76.76 / 75.17 | 63.39 | 57.9 FPS |

- `DQE` 在 `d0→d4→dinf` 严格单调（`F-Learn-Full`：0.9624 → 0.8689 → 0.6648 → 0.4305 → 0.0886 → 0.0000），`|g(cast)−g(d0)|=0.0017`。
- `Global-FiLM` 使 `AP75` 随浊度单调：`dinf 75.17% → d0 76.76%`（+1.59），打破旧 E11 融合惰性。
- **未达预登记主判据**：相对 `B0 / Rule-Fixed` 未拉开 +1.0 mAP。原因：`B0` 的 `Oracle-Cls`（固定框纯改类上界）仅 `63.70%`（+0.17），余下误差几乎全在高 IoU 定位；`TADF` 改动 objectness 使 `d0 AP75` 从 76.04 降到 74.53。

![图 5 Val885 真实检测框定性案例](figures/fig5_qualitative_cases.png)

### 5.3 阶段 2：路径 A 去饱和与 2×2 归因（seed 0）

**表 3：路径 A 配比扫描（同起点、同 SGD 日程，纯声呐部署，`Val885`）**

| 臂 | `beta_cls` | mAP | AP50 | AP75 | AR@100 | 相对 `B0`（mAP / AP75） |
|---|---:|---:|---:|---:|---:|---:|
| `B0` | — | 63.53 | 97.06 | 76.04 | 68.80 | — |
| `B1-obj` | 0.00 | 63.71 | 97.27 | 71.08 | 69.11 | +0.18 / −4.96 |
| `B1-light` | 0.05 | 64.72 | 96.82 | 79.46 | 69.76 | +1.19 / +3.42 |
| **`B1-eq`** | 0.25 | **66.13** | 97.66 | 78.87 | 71.44 | **+2.60 / +2.83** |

*seed 0 下 `beta_cls = 0 → 0.05 → 0.25` 对应 63.71 → 64.72 → 66.13，单调。此处只有 1 个 seed。*

**表 4：阶段 2 双流微调臂（放开 `sonar.neck/head`，AdamW 1e-4，20 轮）**

| 方法 | `d0` | `dinf` | 全谱均值 |
|---|---:|---:|---:|
| `B1-eq` | 66.13 | 66.13 | 66.13 |
| `F-Learn-v2` | 64.84 | 64.45 | 64.74 |
| `M-Cap` | 63.89 | 64.60 | 64.45 |
| `M-Priv` | 63.65 | 64.37 | 64.17 |
| `M-Full` | 63.12 | 64.27 | 63.82 |
| `T-Clear` | 63.26 | 58.74 | — |

所有双流臂**低于**冻结的 `B1-eq`，也低于接在冻结 `B1-eq` 上的 `F-Rule-B1`（66.18–66.28）。仓库记录给出的根因（**推断**，见 [阶段 2 报告](../runs/da-cmold-phase2/README.md) §5）：① AdamW 微调 20 轮使 `det` 损失由 0.98 降到 0.35，洗掉了 SGD 的定位泛化；② 弱教师（`T-Clear 63.26%`）经路径 B 反向牵引（`M-Full d0 63.12%` 几乎对齐 `T-Clear`）；③ `DQE` 在 `ood_marine_snow` 上被高频噪点骗到 `g≈0.99`。该阶段也**登记了 `dinf` 零伤害闸门未过**（`M-Full dinf 64.27%`，比 `B1-eq` 低 1.86）。

### 5.4 阶段 2.5：全冻结底座、`TADF` 剪枝与定型架构（seed 0）

**修正 1–3**：全冻结 `B1-eq` + 有界 `BoundedGlobalFiLM`；强教师闸门（`T-Clear d0 ≥ B1-eq`）；置信耦合 `DQE-v2` + 通用噪声负样本（§3.1）。

**实证剪枝**：首轮保留 `TADF-ClsOnly` 的 `T-Clear-v25` 仅 `64.61%`（`dinf` 锁死 `66.13%`），触发强教师闸门。对同一权重做零训练反事实拆解：

| 同一权重（`Val885 d0`） | 仅 `BoundedGlobalFiLM` | 仅 `TADF` | 两者都开 |
|---|---:|---:|---:|
| `T-Clear-v25` | **66.82 / AP75 79.54** | 63.75 / 74.60 | 64.61 |
| `F-Learn-v25` | **66.80 / AP75 79.17** | 63.35 / 73.80 | 64.19 |

机理（**推断，与对负类偏移实测一致**）：`TADF` 只在每图少数 SimOTA 正格受 BCE 监督，对其余约 8,395 格无约束（实测负类 `dc_min=−12.77`），破坏 $\sigma(\text{obj})\sigma(\text{cls})$ 跨格排序。按预登记规则剪除 `TADF`，保留 `-film` 版本并保留旧存档 `t-clear-v25/`、`f-learn-v25/`。

**表 5：阶段 2.5 定型版全 7 档（seed 0，`Val885`，%）**

| 方法 | `d0` | `d1` | `d2` | `d3` | `d4` | `dinf` | `cast` | 全谱 | 中浑 | AP50 d0/dinf | AP75 d0/dinf | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `B0` | 63.53 | 63.53 | 63.53 | 63.53 | 63.53 | 63.53 | 63.53 | 63.53 | 63.53 | 97.06/97.06 | 76.04/76.04 | — |
| `B1-eq` | 66.13 | 66.13 | 66.13 | 66.13 | 66.13 | 66.13 | 66.13 | 66.13 | 66.13 | 97.66/97.66 | 78.87/78.87 | — |
| `Rule-IQM` | 65.94 | 66.28 | 66.68 | 66.38 | 66.27 | 66.13 | 65.99 | 66.28 | 66.45 | — | — | — |
| `T-Clear-FiLM` | 66.62 | — | — | — | — | 66.13 | — | — | — | 97.66/97.66 | 79.55/78.87 | 教师 |
| `F-Learn-FiLM` | 66.57 | 66.54 | 66.49 | 66.35 | 66.30 | 66.13 | 66.56 | 66.40 | 66.46 | 97.37/97.66 | 79.22/78.87 | 57.0 |
| `M-Cap-FiLM` | 66.55 | 66.53 | 66.41 | 66.33 | 66.27 | 66.13 | 66.55 | 66.37 | 66.42 | 97.37/97.66 | 79.22/78.87 | 57.9 |
| `M-Priv-FiLM` | 66.58 | 66.53 | 66.42 | 66.37 | 66.27 | 66.13 | 66.56 | 66.38 | 66.44 | 97.37/97.66 | 79.23/78.87 | 57.5 |
| **`M-Full-FiLM`** | **66.62** | 66.61 | 66.48 | 66.36 | 66.27 | 66.13 | 66.61 | 66.41 | 66.49 | 97.66/97.66 | 79.56/78.87 | 56.8 |

**表 6：`DQE-v2` 门控（seed 0，均值）与 3 档 OOD（seed 0，mAP %）**

| 模型 | `d0→d1→d2→d3→d4→dinf` | `|cast−d0|` | `ood_d5_veil` | `ood_marine_snow` | `ood_mud_occlude` |
|---|---|---:|---:|---:|---:|
| `M-Full-FiLM` | 0.957 → 0.854 → 0.613 → 0.312 → 0.084 → 0.000 | 0.0075 | **66.16**（g=0.0075） | **66.13**（g=0.0001） | **66.13**（g=0.0000） |
| `Rule-Fixed α=.25 / .60` | w=1.000 | — | 64.60 / 63.72 | 66.12 / 66.11 | 65.60 / 65.06 |
| `Rule-Hard / IQM` | 0 / 0.001（d5）；噪点上 **w=1.000** | — | 66.13 / 66.08 | 66.12 / 66.12 | 66.13 / 66.10 |
| `Rule-DCP` | 0.133 / 1.000 / 0.393 | — | 64.63 | 66.12 | 65.91 |

seed 0 的“已过”闸门：强教师闸门（`T-Clear-FiLM d0 66.62 ≥ 66.13`）、`dinf` 零伤害（四组精确 `66.13`）、DQE 单调与偏色不变、3 档 OOD 门控 < 0.05。**此时只有 seed 0，结论只能是“单 seed 现象”。**

### 5.5 阶段 2.5 的 2-seed 复核（seed 0, 1）

核心流水线对 seed 1 重新训练 `B0 / B1-eq` 并在其上重跑融合（共享冻结的 `Bcam-M / Bcam-deg`）。`multiseed_summary.json` 是**临时汇总（2 seed，`ddof=1`）**，**seed 2 尚未运行**；seed 1 的 `pipeline.log` 显示 7 步全部完成。

**表 7：逐 seed 读数（`Val885` mAP / AP50 / AP75 / AR@100，%）**

| 方法 | seed 0 | seed 1 | 均值 ± std（ddof=1） |
|---|---|---|---|
| `B0` | 63.53 / 97.06 / 76.04 / 68.80 | 64.17 / 95.95 / 77.74 / 70.31 | **63.85 ± 0.45** |
| `B1-eq` | 66.13 / 97.66 / 78.87 / 71.44 | **58.43** / 95.46 / **62.49** / 66.11 | **62.28 ± 5.44**（AP75 70.68 ± 11.58） |
| `T-Clear-FiLM d0` | 66.62 / 97.66 / 79.55 / 71.82 | 57.67 / 94.55 / 60.89 / 65.73 | 62.14 ± 6.33 |
| `F-Learn-FiLM d0` | 66.57 | 57.75 | 62.16 ± 6.24 |
| `M-Full-FiLM d0` | 66.62 / 97.66 / 79.56 / 71.84 | 57.77 / 94.49 / 60.89 / 65.77 | 62.19 ± 6.26 |
| `M-Full-FiLM dinf` | 66.13 | 58.43 | 62.28 ± 5.44 |

**表 8：逐 seed 配对差值（百分点）**

| 比较 | seed 0 | seed 1 | 两 seed 均值 |
|---|---:|---:|---:|
| `B1-eq − B0`（mAP） | **+2.60** | **−5.73** | −1.57 |
| `B1-eq − B0`（AP75） | +2.84 | **−15.25** | −6.21 |
| `T-Clear-FiLM d0 − B1-eq`（强教师闸门，容差 −0.20） | +0.49（过） | **−0.76（失败）** | −0.14 |
| `M-Full d0 − B0` | +3.09 | −6.40 | −1.66 |
| `M-Full d0 − B1-eq` | +0.49 | −0.67 | −0.09 |
| `M-Full 全谱 − B1-eq` | +0.29 | −0.38 | −0.05 |
| `M-Full d0 − F-Learn d0`（特权蒸馏净增） | +0.05 | +0.02 | +0.04 |
| `M-Full 全谱 − F-Learn 全谱` | +0.02 | −0.03 | −0.01 |
| `M-Full 全谱 − Rule-IQM 全谱` | +0.13 | **−0.94** | −0.41 |
| `M-Full OOD d5 − Rule-Fixed(α=.25)` | +1.57 | +0.20 | +0.89 |
| `M-Full OOD d5 − Rule-Fixed(α=.60)` | +2.44 | +1.90 | +2.17 |

![图 6 阶段 2.5：seed 0 与 seed 1 的浊度曲线](figures/fig6_phase25_seed_curves.png)

![图 7 阶段 2.5：seed 敏感性（B1-eq 在 seed 1 塌陷）](figures/fig7_phase25_seed_bars.png)

**表 9：seed 1 上手工规则 vs 学习式融合（全谱均值，%，冻结 `B1-eq(s1)=58.43`）**

| 方法 | seed 0 | seed 1 |
|---|---:|---:|
| `B1-eq` | 66.13 | 58.43 |
| `Rule-Fixed`（α=.25） | 66.18 | **59.39** |
| `Rule-Hard` | 66.07 | 58.59 |
| `Rule-IQM` | 66.28 | 59.00 |
| `Rule-DCP` | 66.08 | **59.45** |
| `F-Learn-FiLM` | 66.40 | 58.09 |
| `M-Full-FiLM` | 66.41 | 58.06 |

**可复现的部分（2/2 seed）**：

- `dinf` 与 3 档 OOD 上学习式融合精确等于底座：seed 1 的 `ood_*` 读数全为 `58.43 / 95.46 / 62.49`，`g_eff` 分别为 0.0048 / 0.0001 / 0.0000。
- 标准 7 档 `DQE-v2` 在两 seed 均严格单调（`F-Learn-FiLM` 两 seed 的 `d0` 门控 96.52 / 96.05，`d4` 7.19 / 7.74）；`|cast−d0|` 分别为 0.40–0.75 与 0.07–0.39（门控值 ×100）。
- 手工规则在 `ood_d5_veil` 上同向受损（seed 1：`Rule-Fixed` −0.20 / −1.90，`Rule-DCP` −0.26）。

**未复现的部分**：

- `B1-eq` 相对 `B0` 的涨点；seed 0 的“全谱、`d0 AP75` 第一”。
- 强教师闸门（seed 1 失败）；seed 1 上 `d0 < dinf`（`M-Full` 57.77 vs 58.43），即清水相机反而使结果更差。
- 数据问题备注：`multiseed_summary.json` 中 `fps` 聚合字段数量级异常（≈5,600，而逐 seed 记录为 55.75 / 54.21 FPS），疑似 ×100 缩放，**本文取逐 seed 数值，不采用聚合字段**（待核）。

---

## 6 讨论

1. **对此前表述的更正**。`handoff.md` 12-09 条与 `da_cmold_paper_notes.md` §6.6 写“全面过关 / 全指标第一”，那是 seed 0 单 seed 的结论。按本项目“单种子与多种子必须分别标注”的规矩，应改称“seed 0 全部预登记闸门通过；seed 1 强教师闸门失败，复核未通过”。**本文不静默改写历史**，在 §7 和 handoff 新条目登记更正。
2. **增量来源的重新归因**。seed 0 的 `B0 → M-Full` 的 +3.09 里，+2.60 来自路径 A（`B1-eq`），而路径 A 在 seed 1 变成 −5.73；融合层相对 `B1-eq` 的净增量是 +0.49 / −0.67，量级与 seed 间 `B0` 的差（63.53 vs 64.17）相当。因此**目前没有证据表明“融合 + 特权蒸馏”本身带来稳定收益**。
3. **塌陷的性质**。seed 1 的 `B1-eq` 相对 `B0` 的损失主要在定位：AP50 仅 −0.49（95.46 vs 95.95），AP75 却 −15.25。结合阶段 2 的 `B1-obj`（只蒸馏 objectness）在 seed 0 就已出现 AP75 −4.96，这提示 **objectness 排序蒸馏对检测头早期状态敏感**（推断，待 `B1-warm` 验证）。
4. **与 RSFusionDet 量级的关系**。外部文献的声光融合增益为 +1.0 ~ +1.5 AP [8]；本文冻结底座下融合净增 +0.49（seed 0），在同一量级的下沿，且未跨 seed 复现。两者数据与协议不同，只用作量级参照。
5. **没有读 `Test885`**。上述全部比较仍在 `Val885` 内完成；`Val885` 既用来选择又用来报告，存在选择偏差，终评读数需另按 `Test885` 记分规则登记。

---

## 7 当前问题与可能的解决方向

> 下列方向均为**预登记前的候选**，未经实验证实；每项均给出可判伪的判据。按 `AGENTS.md` 第 9 条，变更前需先写目的、唯一改动、对照、判定标准与停止条件。

### 7.1 问题清单与证据状态

| # | 问题 | 证据 | 证据层级 |
|---|---|---|---|
| P1 | **路径 A（Z-score CMOLD）跨 seed 不稳**：`B1-eq` 在 seed 1 塌陷（−5.73 / AP75 −15.25），而 `B0` 稳定（63.53 / 64.17） | `multiseed_summary.json` | 原始产物 |
| P2 | **强教师闸门在 seed 1 失败**（`T-Clear d0 − B1-eq = −0.76 < −0.20`），协议要求停止，下游读数仅作记录 | 同上；协议见 [`da-cmold-phase25.md`](../experiment/plans/da-cmold-phase25.md) §5 | 原始产物 |
| P3 | **全局 FiLM 不能校正类别**，甚至恶化：seed 1 的 `Val885` 录音 `101416` 上，`Bcam-deg d0` 错类为 0/81，`B1-s1` 错类 13/81，加 `BoundedGlobalFiLM` 后升到 23/81；同时 `Rule-Fixed / Rule-DCP`（直接按相机 Top-1 类别重打分）反超 `B1-eq` 约 +0.96 / +1.02 | 阶段 2.6 协议；表 9 | 仓库历史记录（录音级读数）+ 原始产物（表 9） |
| P4 | **特权蒸馏净增益近零**：`M-Full − F-Learn` 的 `d0` 差 +0.05 / +0.02，`M-Priv − M-Cap` 仅 +0.01–0.04 | 表 5、表 8 | 原始产物 |
| P5 | **声呐定位瓶颈**：`B1-eq (seed 0)` 在 `Val885` 的 Top-1 框 `IoU≥0.50` 97.9%，`≥0.75` 83.2%，`≥0.85` 54.9%，`≥0.90` 24.7%；归一化误差中横向宽度 `|Δw|/W=0.0386`（约 4.9 波束）最大、径向跨度 `|Δh|/H=0.0220` 次之；仅 11 帧错类，`Oracle-Cls` 上界仅 66.15（+0.02） | [`da-cmold-spatial-geometry-plan.md`](../experiment/plans/da-cmold-spatial-geometry-plan.md) §1 | 仓库历史记录（计划文档内读数；`g0_diagnostics.json` 尚未产生） |
| P6 | **各向同性 letterbox 压缩声呐方位轴**：原图 `128×H`（`H∈{441,603,771,780}`），`128×780` 被缩成 `105×640`，`P3/P4/P5` 横向仅 13.1 / 6.6 / 3.3 个特征格（占 `Val885` 的 27.2%） | 同上 | 仓库历史记录（几何推算，未经训练实验验证） |
| P7 | **验证集小且身兼两职**：`Val885` 仅 11 条录音，同时用于选型、闸门与报告；seed 间 std（5.44）远大于大部分比较的差值（0.02–0.5） | 表 7–8 | 原始产物 + 推断 |
| P8 | **合成退化 ≠ 真实浑水**：`d0–d4` 为物理算子合成，`Bcam-deg` 在合成 `d4` 仍 87.89%，可能掩盖真实场景下的互毒害；真实 ~30 NTU 验证未做 | §4.2 | 推断 |
| P9 | **手工规则的强对照被低估**：`Rule-IQM` 全谱 66.28（seed 0）仅比 `M-Full` 低 0.13；seed 1 上全部规则 > 学习式融合 | 表 9 | 原始产物 |
| P10 | **统计与复现细节**：seed 2 未跑；`multiseed_summary.json` 的 FPS 聚合字段异常；`Val885` 标注血缘未重核 | §5.5 | 原始产物 |

### 7.2 可能的解决方向（带判据）

| 对应问题 | 方向 | 唯一改动 / 对照 | 判据与停止条件 |
|---|---|---|---|
| P1、P2 | **`B1-warm`：定位优先预热**（阶段 2.6，**运行中**） | 路径 A 配比不变，仅加 `--kd-warmup-start 15 --kd-warmup-end 25`；对照 `B1-eq` 与 `B0`（同 seed） | 在 seed 1 上须显著高于 `58.43%` 且 `≥ B0-s1 − 0.5`（即 ≥ 63.67%），否则停止并重审路径 A 设计；通过后补 `B1-warm(seed 0)`、`B0(seed 2)`、`B1-warm(seed 2)`。**当前进度**：seed 1 训练到第 18/50 轮（截至 2026-12-09 18:51），无最终读数 |
| P1 | **其他稳健化候选**（备选，需先登记）：分类项滞后启用、KD 权重低初值、EMA/末若干轮权重平均、固定 `B0` 初始化再蒸馏、`objectness` 蒸馏仅作用于教师高置信格 | 逐项单变量 | 3 seed 的 `ddof=1` std 须 < `B0` 的 2 倍，且均值 ≥ `B0` |
| P3 | **零背景泄露前景语义融合 `SGF`**（阶段 2.6，selftest 已过，**未训练**） | `SemanticFiLM`（7 维前景语义向量）+ `ConvexClsGate`（概率空间凸组合，不动 `obj`），替换 `BoundedGlobalFiLM` | 同种子 `B1-warm` 作冻结底座；`d0 ≥ dinf`、录音 `101416` 错类不得恶化，`M-Full-SGF` 3 seed 均值不低于 `B0 / B1-warm / F-Rule-B1warm`；若全局类别门控也不能赶上 `Rule-Fixed` 类后处理，则登记“类别校正应走后处理”的结论 |
| P3、P9 | **把 `Rule-Fixed` 类后处理作为融合的正式组成部分重新比较** | 学习式权重替换手工 $w$，同样重打分声呐候选框类别 | 全谱均值须同时高于 `Rule-Fixed / DCP / IQM`（seed 1 的 59.45 线） |
| P5、P6 | **阶段 G0：零训练几何诊断** | 对已完训 `B0 / B1` 预测做 `H=441/603/780` 分层 mAP/AP75/AP85/`|Δw|`，并做 `cx/cy/w/h` 单分量 Oracle 替换 | 若 `w/h` 替换上界 < +0.5 mAP，先核查声呐真值框标注噪声边界再继续 |
| P6 | **阶段 G1：各向异性方位保真输入**（如 `384×640`，评测时严格还原到原始 `128×H` 坐标，同一份未改动 `sonar_val_coco.json`） + 可选颈部 3 通道极坐标/量程 CoordConv（零初始化） | `G1-B0-aniso`、`G1-B0-polar` 对 `B0`；`G1-B1-polar` 接 `B1-warm` | `G1-B0` 相对 `B0` `≥ +0.8 mAP` 或 `≥ +1.2 AP75`（尤其 `H=780`）；否则登记并停止 G1A |
| P5 | **阶段 G2：前景几何引导融合 `FG-GeoFusion`**（免外参，仅 Top-$K$ 前景候选的几何+类别令牌，输出 `SpatialGeoFiLM`，参数 < 50K） | 对照无空间坐标的 `Global-FiLM / SGF` | `dinf` 误差 0.00，OOD 零毒害，`d0–d2` 上 mAP 与 AP85 稳定超越全局融合；增益 < +0.2 mAP 则登记“弱几何先验已被吸收”。依据：训练集拟合的几何映射在 `Val885` 上预测声呐宽度 `R²=+0.422`（相机/声呐宽度 `r=+0.789`），水平中心呈镜像负相关 `r=−0.416`（计划文档读数，未复算） |
| P7 | **更严的统计设计** | 每臂 ≥ 3 seed；录音级 bootstrap（以 11 条 `Val885` 录音为重采样单元）给置信区间；报告逐录音 mAP 与 pooled 并列 | 只有差值的 bootstrap 区间不含 0 才下“有增益”的结论；选型改用 `Train` 内的录音级留出折或 `Val885` 的录音交叉，保留 `Test885` 只记一次分 |
| P8 | **真实浑水外部验证** | 自采清水 + ~30 NTU 浑水配对流上跑定型模型，导出 `g_eff(t)` 曲线 | 浑水下相机失效时 `g_eff` 自动降权，声呐读数不低于纯声呐；此项可独立于 2.6 先行准备数据 |
| P4 | **区分“蒸馏无效”与“容量/信号不足”** | 在更弱的声呐底座或非冻结底座上重做 2×2，或换用特征级而非 logit 级教师信号 | `M-Priv − M-Cap` 需在 3 seed 均值上显著 > 0；否则按 `AGENTS.md` 第 10 条，将路径 B 降级为“无增益”的边界结论 |
| P10 | 修正汇总脚本 FPS 聚合、补 seed 2、补 `Val885` 标注血缘核验 | 工程项 | — |

### 7.3 建议的推进顺序（供用户拍板）

1. 等 `B1-warm(seed 1)` 读数（闸门 1），按判据决定是否继续阶段 2.6；失败则回到 P1 备选稳健化。
2. 并行做**零训练**的 G0 几何诊断与表 9 的“规则 vs 学习式”补充分析，不占 GPU 训练时间。
3. 闸门 1 通过后补齐 3 seed 的纯声呐底盘，再决定是否训练 `SGF` 与 G1。
4. 所有 3 seed 的主表确定后，再按 `Test885` 记分规则对**定型模型**各记一次分；论文终稿前补自采浑水验证。

---

## 8 复现信息与限制

- **预登记协议**：[`da-cmold-phase25.md`](../experiment/plans/da-cmold-phase25.md)（含 §4 `TADF` 剪枝登记、§5 多 seed 预登记）、[`da-cmold-phase26.md`](../experiment/plans/da-cmold-phase26.md)、[`da-cmold-spatial-geometry-plan.md`](../experiment/plans/da-cmold-spatial-geometry-plan.md)。
- **代码**：[`da_cmold_phase25.py`](../tools/baselines/da_cmold_phase25.py)。
- **结果报告**：[`runs/da-cmold-phase25/README.md`](../runs/da-cmold-phase25/README.md)、[`selftest.json`](../runs/da-cmold-phase25/selftest.json)、[`multiseed_summary.json`](../runs/da-cmold-phase25/multiseed_summary.json)、[`seed-1/pipeline.log`](../runs/da-cmold-phase25/seed-1/pipeline.log)、[阶段 2 报告](../runs/da-cmold-phase2/README.md)、[阶段 1](../runs/da-cmold-phase1/README.md)、[阶段 0](../runs/da-cmold-phase0/README.md)。
- **已同步总账**：[`runs/README.md`](../runs/README.md)、[`experiment/results.md`](../experiment/results-2026-12-09.md)、[`handoff.md`](../handoff-2026-12-09.md)、[`da_cmold_paper_notes.md`](da_cmold_paper_notes.md)（第六节 6.1–6.6）。
- **本文新增图**：`fig6/fig7` 由 [`figures/make_da_cmold_report_figs.py`](figures/make_da_cmold_report_figs.py) 从 `multiseed_summary.json` 生成（只读）。
- **限制清单**：2 seed（非 3）；`Val885` 单一验证；合成退化；`Test885` 未用；阶段 2.6 无读数；`multiseed_summary.json` 为临时汇总；声呐标注为候选框 + VLM 审阅流程。
- **权重指纹（seed 0）**：`t-clear-film` `b493fa41…`、`f-learn-film` `fcc96a75…`、`m-cap-film` `d764e594…`、`m-priv-film` `886fd420…`、`m-full-film` `e4abe51b…`；seed 1：`b1_eq` `12ddd8d8…`、`m_full_film` `b22d52d5…`（完整见各 README 与 JSON）。

---

## 参考文献

[1] Aydogmus & Erer. *Cross-Modality Object-Level Knowledge Distillation for Enhanced Underwater Sonar Object Detection*. IEEE Access, 2026. doi:10.1109/ACCESS.2026.3666096. 本地原文 `related_work/cmold/`。
[2] CMHD. *Sensors* 26(14):4340, 2026. https://www.mdpi.com/1424-8220/26/14/4340 （作者与全名以 `related_work/cmhd/` 为准，本文未重核）。
[3] Dahn, N., et al. *An Acoustic and Optical Dataset for the Perception of Underwater Unexploded Ordnance*. OCEANS 2024 Halifax, pp. 1–6. https://github.com/dfki-ric/uxo-dataset2024
[4] 本工作区笔记引用的 UAMFDet（JFR 2025）、VIA-SLAM（IEEE TIM 2025）、AOMFDM（Applied Sciences 2026）、CRKD（CVPR 2024）、FDS（ICASSP 2026）：**本文未重新核对原文**，终稿前需补全题录。
[5] Ge, Z., et al. *YOLOX: Exceeding YOLO Series in 2021*. arXiv:2107.08430, 2021.
[6] OpenMMLab. *MMDetection* / *MMEngine*. https://github.com/open-mmlab （版本以运行环境为准）。
[7] Sun, et al. *Logit Standardization in Knowledge Distillation*. CVPR 2024.
[8] RSFusionDet. arXiv:2608.25367, 2026. https://arxiv.org/html/2608.25367v1 （本工作区中文精读：`related_work/papers/rsfusiondet/learning/`）。
[9] Sonar-MASt3R. ICRA 2026, arXiv:2603.13585.
[10] He, K., Sun, J., Tang, X. *Single Image Haze Removal Using Dark Channel Prior*. IEEE TPAMI, 2011.
[11] Perez, E., et al. *FiLM: Visual Reasoning with a General Conditioning Layer*. AAAI 2018.

## 附录 A 术语对照

| 简记 | 含义 |
|---|---|
| CMOLD / CMHD | 跨模态对象级蒸馏 / 对应 Sensors 论文方法 |
| UXO | 水下未爆弹药 |
| `B0 / B1-eq / B1-warm` | 纯声呐基线 / 路径 A 均衡版 / 加定位预热版 |
| `Bcam-M / Bcam-deg` | 清水相机教师 / 退化增强相机 |
| `DQE-v2` | 置信耦合的退化质量估计器 |
| `BoundedGlobalFiLM` / `SemanticFiLM` / `ConvexClsGate` | 全局有界调制 / 前景语义调制 / 概率空间凸组合类别门 |
| `T-Clear-FiLM` | 清晰融合教师（25M） |
| `M-Cap / M-Priv / M-Full` | 2×2 归因三臂 |
| `d0–d4, dinf, cast` | 退化档、全黑、纯偏色 |
| AP50 / AP75 / mAP@[.5:.95] | COCO 指标 |
| recording-level split | 以录音为单位划分，训练与验证录音互斥 |
