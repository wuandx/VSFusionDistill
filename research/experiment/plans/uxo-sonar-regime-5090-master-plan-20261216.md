# RTX 5090 D v2 联合冲刺预登记实验计划（2026-12-16）

> **协议约束**：全程严格遵守 `AGENTS.md` 硬规矩。原研究目录只读；所有模型选择、消融与方法比较均在验证集（UXO `Val1531`、RGBS50 `Val6518`）上完成；**`Test1449`（含 `clean-13`）与 RGBS50 `Test6382` 全程封存不读（`test_content_read = False`）**，仅在最终定型后一次性记分。

---

## 0. 当前前置已完成证据（2026-12-16 核验）

1. **UXO `8seed-b8` 主闭环 24 组已全部完训并回收**（`runs/uxo-sonar-regime-fusion-lite/8seed-b8/*/status.json`，`Val1531` 8 种子均值 ± SD，pooled COCOeval，`df=7` 配对 $t$ 检验）：
   - `B0 + DA-CMOLD-Lite`（$\beta=6.63$）：`d0` **`63.67 ± 6.42%` AP50 / `36.09 ± 3.70%` mAP**，相对 `dinf`（`46.22%`）净增 **`+17.45 ± 5.40` pp（95% CI `[+12.94, +21.97]`，8/8 种子全正）**；`d0→dinf` 门控严格单调（`0.6445 → 0.0000`）；`cast` `64.04%`（`g=0.6471`）；三档 OOD 零掉点（`ood_d5` `46.24% / g=0.0031`，`ood_snow` `46.23% / g=0.0001`，`ood_mud` `46.22% / g=0.0000`）。
   - `C1-zs + DA-CMOLD-Lite`（$\beta=6.63$）：`d0` **`61.24 ± 9.10%` AP50 / `35.63 ± 3.82%` mAP**，相对 `dinf`（`48.20%`）净增 **`+13.04 ± 4.35` pp（95% CI `[+9.40, +16.68]`，8/8 种子全正）**；在重浑浊与极端失效端（`d3` `55.76%`、`d4` `52.40%`、`dinf` `48.20%`、`ood_d5` `48.28%`）均高于 `B0 + Lite`，清水 `d0` 配对差 `−2.43 ± 7.53` pp（95% CI `[−8.72, +3.86]`，跨零）。
   - `C1-orig + DA-CMOLD-Lite`（$\beta=6.64$）：`d0` `51.78 ± 5.61%` AP50（`+11.72 ± 4.35` pp，8/8 种子全正）。
   - **结论**：论文 [da_cmold_sonar_regime_manuscript.md](../../paper/da_cmold_sonar_regime_manuscript.md) 表 5 的 `Val1531` 8 种子主闭环数据已齐备，可先回填；但论文仍缺少关键模块消融，且纯声呐离线底座下界、声呐漏检上限与跨数据集（RGBS50）验证尚未补齐。

2. **融合 A：RGBS50 零训练诊断已完成**（脚本 [diag_rgbs50_oracle_cls.py](../../tools/analysis/diag_rgbs50_oracle_cls.py)，产物 [diag-oracle-cls-s11.json](../../runs/rgbs50-c2kd/diag-oracle-cls-s11.json)，零训练、不干扰本机 `M3-s23`）：
   - 全量 `Val6518`（6,518 帧 / 7,770 GT）：`A0-s11` 定位且认对 `43.3%`（3,363），**定位到但认错类 `11.7%`（909）**，未定位漏检 `45.0%`（3,498）。
   - 双可见子集（3,945 帧 / 4,930 GT）：
     - `base_A0`：`mAP 10.64%` / `AP50 23.77%`
     - `Oracle-Cls` 固定框改类参考：**`mAP 15.41% (+4.77 pp)` / `AP50 37.44% (+13.67 pp)`**
     - 零训练粗暴用 `teacher-M` Top-1 覆盖类别（`score ≥ 0.25`）：**`mAP 12.19% (+1.55 pp)` / `AP50 28.16% (+4.39 pp)`**
     - 典型类别：`frustum` 有 **351/539 个目标被声呐定位但认错类**，`AP50` 从 `0.3% → 61.1%`（Oracle）/ `43.2%`（零训练光学覆盖）；`fake_person` `46.5% → 69.1%`（Oracle）/ `62.3%`（零训练光学覆盖）；同时粗暴硬覆盖损伤了 `uuv`（`54.1% → 42.2%`）和 `octahedron`（`28.6% → 18.6%`），直接证明需要 `DA-CMOLD-Lite` 的软对数几率门控而非硬覆盖。
   - **立项结论**：RGBS50 既有显著的改类空间（`+13.67 pp` 双可见 / `+7.37 pp` 全量 `Val6518`，适合直接迁移 `DA-CMOLD-Lite` 做双数据集验证），又有 `45.0%` 的漏检空间（适合用 `Gated-ReLU-SCAM` 冲击上限）。

---

## 1. 总体排期与优先级（RTX 5090 D v2，24 GiB）

为最大化论文产出与算力利用率，按 **4 个顺序波次（Wave 1 → Wave 4）** 串行/并行推进，每波设明确停点，过线才扩种子：

| 波次 | 任务块 | 核心目的 | 运行规模 | 5090 预估耗时 |
| :---: | :--- | :--- | :--- | :---: |
| **Wave 1** | **论文必补消融组（`UXO-Abl`）** | 补齐 `da_cmold_sonar_regime_manuscript.md` 审稿人必问的 `DQE-v2` / `BayesianLogOddsGate` / `C1-zs` 混杂拆取消融 | 7 组 × 3 种子（`seed 0–2`）= 21 组（4 路并行） | ~1.5 小时 |
| **Wave 2** | **蒸馏想法 1：`UXO SonarAug-KD`** | 突破离线蒸馏瓶颈，显著拉高纯声呐在未见外观域的保底底座 | 2 臂（`B0+SonarAug` vs `C1-zs+SonarAug`）× 3 种子 = 6 组（过线再补 5 种子） | ~1.5 小时（探路） |
| **Wave 3** | **RGBS50 双数据集融合验证（`RGBS50-Lite`）** | 将 `DA-CMOLD-Lite`（含候选置信软门控）迁至 RGBS50，升级论文为双数据集验证 | 1 光学退化分支（或复用 `teacher-M`）+ 3 种子 `A0 + Lite`（含 10 档退化/OOD 评测） | ~2.5 小时 |
| **Wave 4** | **融合 B：`Gated-ReLU-SCAM` 稀疏特征融合** | 突破固定框 `Oracle-Cls` 上限，挽救 UXO `gray_fog` 与 RGBS50 漏检框，同时守住零毒害回退 | UXO 3 种子探路（`B0` `seed 0–2`）；过线后扩至 RGBS50 | ~2.0 小时（UXO 探路） |

---

## 2. Wave 1：论文 `da_cmold_sonar_regime_manuscript.md` 必补消融实验

### 2.1 目的
把当前论文里已主张但尚缺单变量消融证据的 3 个关键环节全部补齐，确保投稿无结构性审稿漏洞：
1. **`DQE-v2` 内部组件消融**（证明深度颈部统计、6 维物理清晰度、$g_{\text{conf}}$ 置信度硬门限各自不可替代）；
2. **`BayesianLogOddsGate` 位置与训练策略消融**（严格分离“NMS 前 vs NMS 后”、“`son_cls_drop` 作用”与“冻结声呐底座防过拟合”）；
3. **离线蒸馏 `C1-orig` vs `C1-zs` 混杂拆解**（分离“类别权重 `2.0 → 1.0`”与“Z-Score 标准化”各自的贡献）。

### 2.2 实验矩阵（每组固定 3 种子 `seed 0–2`，严格单变量改动）

统一基线对照：Wave 1 融合消融全部固定同种子 `B0`（阶段 2 确定性权重）+ 同一冻结 `Bcam-deg-regime` + 校准参数 `β∈(1.0, 12.0), β_init=8.0`，与 `8seed-b8` 的 `B0 + DA-CMOLD-Lite (seed 0–2)` 同口径比较（`Val1531` 10 档 pooled `AP50` / `mAP` 与门控统计）。

| 编号 | 臂名 | 唯一改动（相对完整 `DA-CMOLD-Lite` / `C1-orig`） | 预期检验假说与判定标准 |
| :---: | :--- | :--- | :--- |
| **W1-1** | `Abl-NoGconf` | 去掉式 (6) 的 $g_{\text{conf}}$ 硬门限（直接 $g_{\text{eff}} = g_{\text{vis}}$） | 检验在 `ood_marine_snow` 与 `ood_mud_occlude` 下是否出现门值抬升（$>0.02$）或掉点，证明 $g_{\text{conf}}$ 对海洋雪/暗泥的屏障作用 |
| **W1-2** | `Abl-NoIQM` | 去掉 6 维物理清晰度 $\mathbf{u}_{\text{iqm}}$（仅保留颈部统计 + 4 维置信统计） | 检验 `cast` 纯偏色漂移 $|\text{cast}-d_0|$ 是否增大、6 档单调性是否受损 |
| **W1-3** | `Abl-NoNeck` | 去掉 768 维深度颈部统计 $\mathbf{u}_{\text{neck}}$（仅保留 10 维物理 + 置信统计） | 检验 `ood_d5_veil` 极浑面纱下是否出现门值泄露与掉点，证明深度语义特征的必要性 |
| **W1-4** | `Abl-PostNMS` | 保留完全相同的已训练 `DQE-v2` 权重 $g_{\text{eff}}$ 与光学分布 $\mathbf{p}_{\text{cam}}$，将类别融合移至 **NMS 之后** 做概率加权（零训练直接复算 `8seed-b8` 权重，或同配方评测） | 严格隔离“NMS 前对数几率门控”相对“NMS 后学习门控”的净增益（预期 `d0` 落后 ≥ 10 pp） |
| **W1-5** | `Abl-NoClsDrop` | 训练 `DA-CMOLD-Lite` 时将 `son_cls_drop` 由 `0.25` 设为 `0.0` | 检验在全见过档 `Train1445` 上关闭 `son_cls_drop` 是否导致 `learned_beta` 显著回落、验证 `d0` 增益下降 |
| **W1-6** | `Abl-UnfrozenHead` | 解冻声呐检测头（与 `DQE-v2`/`Gate` 联合微调 20 轮，保持其余配方一致） | 检验解冻声呐头是否导致 `dinf` 黑屏回退崩盘（相对 `B0` 掉点）或跨声呐档过拟合 |
| **W1-7** | `C1-orig-w1` | 在阶段 2 确定性单流蒸馏上，保持无 Z-Score 的原始 $\tau=2$ KL，但将类别项有效权重由 `2.0` 降为 `1.0`（与 `C1-zs` 完全一致） | 拆解 `C1-zs − C1-orig` 的整包差异：`(C1-orig-w1 − C1-orig)` 为降权重贡献，`(C1-zs − C1-orig-w1)` 为 Z-Score 独立贡献 |

- **停止条件**：任何融合消融臂出现 NaN、权重校验失败或 `W1-4` 重算与 `dinf` 基线不一致立即停机排查。`W1-4` 可直接复用 `8seed-b8` 已完训权重做零训练评测（分钟级完成）。

---

## 3. Wave 2：蒸馏想法 1 — UXO 声呐外观扰动 + 清晰光学一致性蒸馏（`SonarAug-KD`）

### 3.1 目的
解决当前论文第 IV-D 节的核心痛点：在 `Train1445`（全为清晰声呐档）上，纯声呐学生在训练集上自身分类接近满分，导致离线蒸馏 `C1-zs` 相对 `B0` 仅 `+1.98 pp`（95% CI 跨零）。通过在训练期对声呐图像施加**物理/频域外观域扰动**，同时保持配对光学教师 `Tcam` 输入为清水原图，逼迫声呐学生借助光学语义学会跨声呐外观域不变的特征表示，从而显著抬升系统在黑屏/极浑下的**纯声呐保底底座**。

### 3.2 声呐外观扰动算子设计（仅作用于训练期声呐输入，光学教师严格保持清水原图）
为避免“照着验证集手调过拟合”，只使用通用声学成像退化先验（每帧按概率 $p=0.5$ 随机采样 1–2 项组合）：
1. **加性灰雾混响背景**：将声呐背景底噪均值抬升并压缩动态范围（$I'_s = (1-\gamma) I_s + \gamma \mu_{\text{fog}} + \mathcal{N}(0,\sigma^2)$，$\gamma \in [0.15, 0.55]$）；
2. **局部多径条纹/旁瓣干扰**：在极坐标距离/方位方向叠加随机低频正弦或平滑带状亮条纹（幅度 $\in [0.05, 0.25]$）；
3. **声学对比度与斑点衰减**：随机 Gamma 拉伸（$\gamma \in [0.6, 1.8]$）+ 乘性 Rayleigh/Gamma 散斑噪声。

### 3.3 唯一改动与双臂严格对照（`Train1445 / Val1531`，`UXO_DETERMINISTIC=1`）
为严格区分“声呐数据增强本身的收益”与“光学蒸馏在声呐扰动下的净增益”，必须并行设置两臂（先跑 `seed 0–2`，与阶段 2 已有 `B0` 和 `C1-zs` 同初值、同 9,050 步）：
- **对照臂 `B0-SonarAug`**：仅对纯声呐训练加入上述声呐外观扰动，无光学教师；
- **实验臂 `C1-zs-SonarAug`**：完全相同的声呐外观扰动与随机种子 + 冻结清水光学教师 `Tcam` 的 `C1-zs` 蒸馏（Z-Score KL + obj MSE）。

### 3.4 判定标准与停止条件
- **主端点**：`Val1531` pooled `AP50`（并报 `mAP@[.5:.95]` 与未见档 `AP50`，特别是 `gray_fog` 与 `floor_ellipse`）。
- **扩种子门槛（3 种子探路 → 8 种子确认）**：
  1. `C1-zs-SonarAug` 相对 `B0`（阶段 2 同种子）均值提升 **$\ge +5.0$ pp** 且 3/3 种子为正；
  2. 且 `C1-zs-SonarAug − B0-SonarAug` 净蒸馏收益 **$\ge +1.5$ pp**（至少 2/3 种子为正），证明增益不只来自数据增强。
- **扩展路径**：若过线，补齐 `seed 3–7`（共 8 种子），并在最佳新底座上套用 `DA-CMOLD-Lite` 验证“强底座 + 在线门控”的叠加效果。若未过线，保留 3 种子结果如实记录并停在探路阶段，不强行扩种子。

---

## 4. Wave 3：RGBS50 双数据集验证 — `RGBS50 + DA-CMOLD-Lite`

### 4.1 目的
基于第 0 节零训练诊断（RGBS50 双可见帧 `Oracle-Cls` 高达 `+13.67 pp` AP50、`frustum` 从 `0.3% → 61.1%`），将论文核心方法 `DA-CMOLD-Lite` 迁移至第二个公开水下声光基准 **RGBS50（v2 冻结划分，7 类，`Train19021 / Val6518`）**，同时在真实单端出视野（仅声呐可见 2,573 帧）与 10 档合成光学退化/OOD 协议下检验跨数据集泛化与零毒害回退能力。

### 4.2 关键适配（保持方法核心一致，仅做必要多类/出视野兼容）
1. **冻结声呐底座**：直接复用本机已完训并校验的 `A0-s11`、`A0-s23`、`A0-s37`（待本机队列完训后同步至 5090；`s11` 与 `s23` 已就绪，可先启动）；
2. **冻结退化增强光学支路 `Bcam-deg-rgbs50`**：在 RGBS50 `train-camera.jsonl`（12,330 帧）上以与 UXO 相同的四效应物理退化增强（`d0–d4` + `cast`）训练 YOLOX-M（或 YOLOX-S，优先 YOLOX-M 以对齐 `teacher-M` 的 37.87% 强基线，20 轮，batch 8）；
3. **融合模块**：保持 `DQE-v2` + NMS 前 `BayesianLogOddsGate`（7 类，$52,898$ 量级参数，严格 $\Delta\text{Box}\equiv 0, \Delta\text{Obj}\equiv 0$）；
   - **RGBS50 仅声呐可见帧保护**：对于无配对光学图（`optical == null`）的帧，自动设 `v_cam = 0`，触发式 (5) 精确归零回退至 `A0`；
   - **软门控防硬覆盖退化**：利用 `BayesianLogOddsGate` 连续对数几率加法替代零训练的硬类别覆盖，重点检查是否能在拉升 `frustum` / `fake_person` 的同时守住 `uuv` 与 `octahedron` 不掉分。

### 4.3 判定标准与停止条件
- **前置自检**：通过与 UXO 相同的 5 项 CUDA 数学断言自检（冻结权重 SHA 不变、`ΔBox=0`、`ΔObj=0`、`dinf` 与 `v_cam=0` 精确零误差）。
- **过关标准（`Val6518` 3 种子均值）**：
  1. 双可见子集 `d0` `AP50` 相对 `A0` 提升 **$\ge +4.0$ pp** 且超过零训练硬覆盖基线（`+4.39 pp`）或 `mAP` 提升 **$\ge +2.0$ pp**，且 `uuv` 不出现硬覆盖式的显著掉分；
  2. 全量 `Val6518` `d0` 稳定超过 `A0`（3/3 种子为正）；
  3. 6 档浊度门控单调、三档 OOD 门值 `< 0.02` 且 `AP50` 零掉点。
- **Test 边界**：RGBS50 `Test6382` 全程封存不读。

---

## 5. Wave 4：融合 B — `Gated-ReLU-SCAM` 退化门控稀疏特征融合

### 5.1 目的
直接攻克当前论文第 V.3 节明确指出的结构上限：固定框改类无法挽救声呐完全漏检的目标（UXO `gray_fog` 251/502 帧漏检；RGBS50 `Val6518` 45.0% 漏检）。结合 RGBS50 原论文 SCANet 的 `ReLU` 稀疏空间交叉注意力（抑制双端背景差异，避免之前 `BoundedGlobalFiLM` 的全局背景泄露）与本文 `DQE-v2` 退化门控，探索**可救回漏检且保留极端退化零毒害回退**的轻量特征级融合。

### 5.2 模块结构（外挂适配器式，严格保底）
在冻结声呐颈部 `P3/P4/P5`（或仅先在语义最强的 `P4/P5` 降维空间以控参防过拟合）与冻结退化光学颈部之间插入 `Gated-ReLU-SCAM`：
1. 将双端颈部特征线性投影到低维公共交互通道 $d=64$（`Q_s, K_r, V_r` 或按 SCANet 变体同时测试 `V_s` 聚合 vs `V_r` 语义注入）；
2. 计算 **ReLU 稀疏空间交叉注意力**（替代 Softmax，将不相关背景响应严格置零）：
   $$A_{s\leftarrow r} = \text{ReLU}\!\left(\frac{Q_s K_r^T}{\sqrt{d}}\right) / (N_r + \epsilon)$$
3. 经 **零初始化（Zero-Init）** 的输出投影与 `DQE-v2` 有效门值 $g_{\text{eff}}$ 调制后以残差加回声呐颈部：
   $$F_s^{\text{fused}} = F_s + g_{\text{eff}} \cdot \text{ZeroInit}\!\big(\text{Proj}(A_{s\leftarrow r} V)\big)$$
4. 声呐主干与颈部主路严格冻结，检测头固定（或仅解冻极轻量的适配层），当 $g_{\text{eff}} = 0$（黑屏、`v_cam=0`、海洋雪、暗泥）时代码路径经 `torch.where` 精确返回原特征 $F_s$，保证 **$\Delta\text{Box}\equiv 0,\; \Delta\text{Obj}\equiv 0$ 恒等回退**。

### 5.3 对照、判定标准与停止条件（先 UXO `seed 0–2` 探路）
- **对照基线**：同种子 `B0 + DA-CMOLD-Lite`（来自 `8seed-b8` `seed 0–2`）与 `Oracle-Cls` 固定框参考值。
- **核心观测指标**：`Val1531 d0` 总体 `AP50` / `mAP`、**`gray_fog` 子集 `AP50` 与 `R50`（是否真正拉回漏检框）**、3 档 OOD 零掉点与 FPS 开销。
- **成功判据（扩展至 8 种子及 RGBS50 的门槛）**：
  1. `dinf` 与 3 档 OOD 均通过零毒害自检（门值 `< 0.02`，`AP50` 零掉点）；
  2. `Val1531 d0` 3 种子均值超过同种子 `B0 + DA-CMOLD-Lite` 至少 **`+2.0` pp**，且 `gray_fog` 召回率 `R50` 有明确实质提升（$\ge +5.0$ pp）。
- **停止条件**：若出现类似历史 `BoundedGlobalFiLM` 的跨录音过拟合（`d0` 低于 `DA-CMOLD-Lite` 或 `d0 < dinf` 倒挂），立即停在 3 种子探路阶段，将该结果作为论文“特征级 vs 决策级（NMS 前对数几率）融合边界”的强实证对照写入第 IV/V 节，不盲目扩训。

---

## 6. 5090 执行前检查清单（按顺序推进）

- [ ] **回填现有成果**：将 `8seed-b8` 已完训的 24 组 `Val1531` 8 种子读数（含 `df=7` 配对 $t$ 区间）回填至 `paper/da_cmold_sonar_regime_manuscript.md` 表 5，同时保持 `Test1449` 列封存占位。
- [ ] **启动 Wave 1（`UXO-Abl`）**：先跑零训练 `W1-4`（`Abl-PostNMS`），再在 5090 上 4 路并行提交 `W1-1, W1-2, W1-3, W1-5, W1-6, W1-7`（18 组训练，约 1.5 小时）。
- [ ] **启动 Wave 2（`UXO SonarAug-KD`）**：提交 `B0-SonarAug` 与 `C1-zs-SonarAug`（`seed 0–2`，6 组，约 1.5 小时）。
- [ ] **启动 Wave 3（`RGBS50-Lite`）**：同步 RGBS50 `train/val` 帧与 `A0-s11/s23`（及待完训 `s37`）至 5090，训 `Bcam-deg-rgbs50` + 3 种子 `DA-CMOLD-Lite`。
- [ ] **启动 Wave 4（`Gated-ReLU-SCAM`）**：完成 5 项 CUDA 零毒害自检后，在 UXO `B0` `seed 0–2` 上运行探路，按判据决定是否扩种子及迁至 RGBS50。
- [ ] **最终盲测（仅在全部方法冻结后执行唯一一次）**：在 `Test1449`（并单列 `clean-13` 子集）与 RGBS50 `Test6382` 上一次性记分定稿。

---

## 7. Wave 2B 预登记：`UXO-Wave2B-SonarAug-Lite`（2026-12-16）

- **实验名**：`uxo-wave2b-sonaraug-lite`（输出目录 `runs/uxo-sonar-regime-fusion-lite/wave2b-sonaraug-lite/`，脚本 [queue_uxo_wave2b_sonaraug_lite.py](../../tools/baselines/queue_uxo_wave2b_sonaraug_lite.py)）。
- **目的**：验证“声呐外观增强救漏检（`B0-SonarAug`）+ 在线退化门控改类（`DA-CMOLD-Lite`）”双端叠加，在守住 OOD 零毒害前提下抬高 `Val1531` 上限。
- **唯一改动**：将 `8seed-b8` 中冻结纯声呐底座 `b0-sonar-seed{0,1,2}.pth` 替换为同种子 `Wave 2` 的 `wave2/b0-sonaraug/seed{0,1,2}/raw_epoch_9050steps.pth`。其余严格固定：冻结 `bcam-deg-regime/raw_epoch_9050steps.pth`、`DQE-v2`、`BayesianLogOddsGate`（`β∈(1.0,12.0), β_init=8.0`，`son_cls_drop=0.25`，20 轮，batch 8，workers 0，pin_memory false）。
- **对照**：同种子 `B0-SonarAug` 自身 `dinf`（3 种子均值 `75.95%` AP50）及原 `B0 + DA-CMOLD-Lite`（`seed 0–2` `d0` 均值 `68.15%` AP50）。
- **判定标准与停止条件**：先过 5 项 CUDA 自检；`d0` 相对 `dinf` 净增 `≥ +3.0` pp AP50 且 3/3 种子为正；6 档浊度门控单调，三档 OOD 门值 `< 0.02` 且零掉点。任一自检失败、出现 NaN 或 `d0 < dinf` 立即停机；过线后汇报再决定是否扩训 `seed 3–7`，不碰 `Test1449`。

---

## 8. Wave 2C 预登记：`B0-SonarAug` 与 `B0-SonarAug + DA-CMOLD-Lite` 8 种子扩训及 `Test1449` 一次性盲测（2026-12-16）

- **实验名**：`uxo-wave2c-sonaraug-8seed`
  - 底座补训输出目录：`runs/uxo-sonar-regime-fusion-lite/wave2/b0-sonaraug/seed{3..7}/`（与已有 `seed{0..2}` 合并为 8 种子）；
  - 融合补训输出目录：`runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/b0-sonaraug-seed{3..7}/`（与已有 `seed{0..2}` 合并为 8 种子，保留已完成产物不重跑）。
- **目的**：鉴于 `seed 0–2` 探路已确立正交叠加成立（`Val1531`：`B0 51.64%` → `B0+DA-CMOLD-Lite 68.15%` → `B0-SonarAug 75.95%` → **`B0-SonarAug+DA-CMOLD-Lite 86.45%`**，OOD 门值 `0.0000–0.0049` 零掉点），将 `B0-SonarAug` 与 `B0-SonarAug + DA-CMOLD-Lite` 补齐 `seed 3–7` 至完整 8 种子（`seed 0–7`），与论文 `8seed-b8` 同口径统计汇总，并在全部模型冻结后执行 `Test1449`（含 `clean-13`）唯一一次盲测。
- **唯一改动**：仅扩训 `seed 3–7`；严格锁定全部超参、算子、数据划分（`Train1445 / Val1531`、`UXO_DETERMINISTIC=1`）、冻结光学支路（`bcam-deg-regime/raw_epoch_9050steps.pth`）、融合超参（`β∈(1.0,12.0), β_init=8.0`，`son_cls_drop=0.25`，20 轮 / 3,620 步，batch 8，workers 0，pin_memory false）。不重跑 `C1-zs-SonarAug`、表 4 手工规则、表 5/6 消融及 `Gated-ReLU-SCAM`。
- **对照**：同 8 种子 `B0-SonarAug` 自身 `dinf`、`8seed-b8` 原 `B0`（`46.22%`）与原 `B0 + DA-CMOLD-Lite`（`63.67%`），`df=7` 配对 $t$ 检验（$t_{0.975,7}=2.3646$）。
- **判定标准与停止条件**：
  1. 每组融合训练前必须通过 5 项 CUDA 零毒害自检；任一种子出现 NaN/OOM、自检失败或 `d0 < dinf` 严重异常立即停机排查；
  2. `Val1531` 上 `B0-SonarAug + DA-CMOLD-Lite` 的 `d0 − dinf` 净增 95% CI 不含 0（且 ≥ 7/8 种子为正），三档 OOD 门值 `< 0.02` 且零掉点；
  3. 仅当 `seed 0–7` 全部完训、冻结且无任何调参需求后，对 `Test1449`（20 录音）及 `clean-13`（13 录音 / 885 对）执行唯一一次只读盲测记分，无论高低均如实登记，绝不复跑挑种子。
