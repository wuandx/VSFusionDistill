# 预登记：Wave 8 · 空频耦合退化质量估计器（`SF-DQE`）3 种子受控探路方案（2026-12-27）

> **实验代号**：`UXO-Wave8-SF-DQE-Pilot`（核心 Stage 8A：UXO `Val1531` 3 种子探路；可选 Stage 8B：`RGBS50 Val6518` 3 种子跨数据集复验）  
> **当前状态**：已完成 9/9 组完训回收、SHA-256 核验与 `Val1531` 汇总，按第 5 节门槛判定 **`NO-GO`（立即止损，不扩 8 种子，未触碰 `Test1449` 与 `Test6382`）**；汇总见 [wave8_val1531_3seed_summary.json](../../runs/uxo-sonar-regime-fusion-lite/wave8-sf-dqe-pilot/wave8_val1531_3seed_summary.json) 与 [results.md](../results-2026-12-29.md)  
> **前置实证**：零训练全量频谱诊断 [diag_val1531_freq_degradation.py](../../tools/analysis/diag_val1531_freq_degradation.py) · [val1531_freq_diag.json](../../runs/uxo-sonar-regime-fusion-lite/freq-diag/val1531_freq_diag.json) · [四联诊断图](../../runs/uxo-sonar-regime-fusion-lite/freq-diag/fig_val1531_freq_degradation_diag.png) · [相位/幅度实图](../../runs/uxo-sonar-regime-fusion-lite/freq-diag/fig_val1531_phase_amp_strip.png)

---

## 0. 绝对红线与协议边界

1. **原研究目录只读、历史产物零覆盖**：不修改 `D:\agent_workspace\水下\声呐目标检测` 及任何既有 `wave1` / `wave2` / `8seed-b8` / `rgbs50-lite` 权重与 JSON；本实验全部新产物写入独立目录 `runs/uxo-sonar-regime-fusion-lite/wave8-sf-dqe-pilot/`（及可选 `runs/uxo-sonar-regime-fusion-lite/rgbs50-wave8b-sf-dqe/`）。
2. **探路期零测试集接触**：Stage 8A 仅读 `Train1445 / Val1531`（17 / 19 条互斥录音），可选 Stage 8B 仅读 `RGBS50 Train19021 / Val6518`，**严禁读取 `Test1449` 与 `Test6382`**（所有训练与汇总 JSON 强制登记 `test_content_read = False`）。全部特征设计、对照比较与 Go/No-Go 判定 100% 在验证集完成，绝不据测试集调参或挑特征。
3. **设备隔离与波次不冲突**：
   - UXO Stage 8A 在远端 RTX 5090 D v2（仅用已有 UXO 数据，启动前须确认与当前 `Wave 7` 任务不冲突、不抢占显存）或空闲本机执行；
   - 可选 `RGBS50` Stage 8B **严禁向 5090 传输 RGBS50 图像**，仅在本机 WSL RTX 5060 Ti 执行。
4. **训练托管与看板 4 项硬验收**：凡正式启动训练，必须严格按 `AGENTS.md`（2026-12-16 规范）通过 Windows 持久计划任务托管、前后端全链路注册（`fusion_camera_probe.py` / `monitor.py` / `app.js` `canLink` + `node --check`）并实测公网 3 个接口后，方可汇报启动完成。

---

## 1. 研究目的与物理动机

现有论文主线 `DA-BLOG` 采用置信耦合退化质量估计器 `DQE-v2`（`u_neck` 768 维 + `u_iqm` 6 维空域物理清晰度 + `u_conf` 4 维 + 硬门限 `g_conf`），在 UXO 完整版上已实现三档零训练 OOD（`ood_d5_veil / ood_marine_snow / ood_mud_occlude`）零掉点回退，但仍有两处明确的机理与跨场景提升空间：

1. **视觉退化分支 `g_vis` 独立抗海洋雪能力偏弱**：在既有 Wave 1 消融 [w1-1-nogconf](../../runs/uxo-sonar-regime-fusion-lite/wave1/w1-1-nogconf/)（`B0` 底座、`seed 0–2` 关掉 `g_conf`，仅靠 `g_vis` 判别）中，`ood_marine_snow` 门值由 `0.0000` 飙升至 **`0.0215`（逐种子 `0.0182 / 0.0243 / 0.0219`，突破 `< 0.02` 安全阈值）**，`ood_mud_occlude` 升至 `0.0137`，`ood_d5_veil` 升至 `0.0089`。原因在于原 `u_iqm` 的拉普拉斯方差与 Sobel 梯度均为空域导数算子，海洋雪高频亮斑反而使其数值超过清水（`Lap: 0.567 → 1.236`）。
2. **`RGBS50` 复杂真实背景下已观测到真实 OOD 门值泄露**：在 [rgbs50-lite](../../runs/uxo-sonar-regime-fusion-lite/rgbs50-lite/val6518_3seed_summary.json)（3 种子 `Val6518`）中，当光学检测器在海洋雪或极浑白雾下偶发误检（`g_conf > 0`）时，原纯空域 `g_vis` 未能完全拦截，导致 `ood_marine_snow` 均门值升至 `0.0147`（`s37` 单帧高达 `0.3670`）、`ood_d5_veil` 均门值 `0.0059`（`full Δ = -0.0855 pp`）。
3. **零训练全量频谱诊断提供的物理依据（`Val1531` 1,531 帧 × 9 档实测）**：
   - 二维傅里叶径向功率谱对三类退化具有清晰的物理正交指纹：纯偏色 `cast` 与清水 `d0` 频谱几乎逐点重合（偏移 `≤ 0.0008 σ`）；浑水散射导致低通能量塌陷；海洋雪将超高频（$f \in (0.32, 0.50]$）能量占比从清水 `0.9%` 暴涨至 `57.5%`，谱衰减斜率 $\alpha$ 从自然图像 `2.67` 塌至白噪平台 `0.19`（`log_ultra_to_mid` 单特征零训练 `AUROC = 1.0000`）；
   - 同时实测发现极重模糊下的 8-bit 量化底噪会使纯频域比值非单调反弹（`d0→d5` `ρ = -0.832` 弱于空域 `Laplacian` 的 `-0.986`），故必须**保留原 6 维空域特征、追加轻量频域物理量（空频互补）**，而不可替换空域；
   - `320×180` 分辨率 FFT 单帧 CPU 仅 **`0.85 ms`**，仍保持 `ood_marine_snow / ood_mud_occlude` `AUROC = 1.0000`、`ood_d5_veil` `0.9792`。

**核心科学问题**：在不改动冻结双底座、训练数据（沿用现有通用 `noise_fail`，零海洋雪 OOD 泄露）与超参的前提下，仅在 `DQE-v2` 中以**极轻量空频互补物理特征（`SF-DQE`，全网仅 `+96` 可训参数）**替换纯空域 6 维 `u_iqm`，能否：
1. 在 `w/o g_conf` 消融下显著压低独立视觉分支 `g_vis` 对海洋雪与暗泥的门值泄露；
2. 在主线完整版 `B0-SonarAug + DA-BLOG` 上完全保住清水/偏色精度、6 档单调性与三档 OOD 零掉点；
3. （可选 Stage 8B）在 `RGBS50 Val6518` 上直接压低已暴露的海洋雪/极浑面纱泄露。

---

## 2. 唯一改动与冻结数学规格

### 2.1 唯一改动：`u_iqm`（6 维空域）→ `u_sf_iqm`（9 维空频联合）

新建无参特征函数 `compute_spatial_freq_iqm_vec(img_bgr: np.ndarray) -> np.ndarray`（输出 `float32[9]`）：
- **全黑边界**：若 `img_bgr.max() <= 0`，严格返回全零 `np.zeros(9, dtype=np.float32)`。
- **前 6 维（原空域物理特征，逐位不变）**：直接调用既有 `da_cmold_models.py::compute_physical_iqm_vec(img_bgr)`。
- **后 3 维（新增零参数频域物理特征，冻结公式，不含任何数据集拟合统计量）**：
  1. 将 `img_bgr` 用 `cv2.INTER_AREA` 缩至固定分辨率 **`320×180`**，转灰度并除以 `255.0` 得 $I \in [0, 1]^{180 \times 320}$；
  2. 计算均值 $\bar{I}$ 与方差 $\text{Var}(I)$，去均值并乘以 2D Hann 窗 $W_{\text{Hann}}$ 得 $I_w = (I - \bar{I}) \odot W_{\text{Hann}}$，执行实数 2D-FFT $F = \text{rfft2}(I_w)$ 与 Parseval 归一化功率谱 $P = |F|^2 / (180 \times 320)$；
  3. 按各向同性归一化空间频率 $f = \sqrt{f_x^2 + f_y^2}$ 与 `rfft2` 对称重数 $m(f_x) \in \{1, 2\}$ 加权计算以下 3 项（全部按固定物理常数缩放至约 `[-2, +2]`，与前 6 维量纲齐平）：
     - **维 6 · 超高频/中频对数能量比**（海洋雪/高频冲激噪点物理指纹）：
       $$u_6 = \frac{\text{clip}\!\left(\log_{10}\frac{E_{\text{ultra}} + 10^{-12}}{E_{\text{mid}} + 10^{-12}},\; -4.0,\; 2.0\right)}{2.0}, \quad E_{\text{mid}}: f\in(0.04, 0.16],\; E_{\text{ultra}}: f\in(0.32, 0.50]$$
     - **维 7 · 径向功率谱 $1/f^\alpha$ 衰减斜率**（区分自然清晰纹理 $\alpha\approx 2.6$、低通散射 $\alpha\ge 3.5$ 与平坦白噪 $\alpha\approx 0.2$）：
       在 36 个对数等距径向 bin（$[0.005, 0.50]$）中取 $f \in [0.02, 0.45]$，对各 bin 平均功率对数 $\log_{10}(\bar{P}_b + 10^{-12})$ 关于 $\log_{10} f_b$ 做最小二乘斜率 $\alpha = -\hat{k}$，归一化：
       $$u_7 = \frac{\text{clip}(\alpha,\; 0.0,\; 6.0)}{3.0}$$
     - **维 8 · 交流/直流对数能量比**（补齐绝对对比度单调衰减信号，防止极端模糊下 8-bit 量化反弹）：
       $$u_8 = \frac{\text{clip}\!\left(\log_{10}\frac{\text{Var}(I) + 10^{-8}}{\bar{I}^2 + 10^{-4}},\; -5.0,\; 1.0\right)}{3.0}$$

### 2.2 固定不变项（严格单变量控制）

| 组件 | 原 `DQE-v2` 基准 | 本次 `SF-DQE` | 差异 |
| :--- | :--- | :--- | :--- |
| 冻结声呐底座 | `B0`（`8seed-b8`） / `B0-SonarAug`（`wave2`） | 同路径、同 SHA-256 冻结权重 | 无 |
| 冻结光学支路 | `bcam-deg-regime/raw_epoch_9050steps.pth` | 同路径、同 SHA-256 冻结权重 | 无 |
| `DQE` 结构与可训参数 | `iqm_dim=6, conf_dim=4` → `52,898` 参数 | `iqm_dim=9, conf_dim=4` → **`52,994` 参数** | 仅 `iqm_proj[0]` `+96` 参数 |
| `BayesianLogOddsGate` & `g_conf` | $\beta\in(1.0,12.0), \beta_0=8.0$; `g_conf` `[0.05, 0.25]` | 完全一致 | 无 |
| 训练退化谱与负样本 | `TRAIN_P25_LEVELS`（含 8% 通用 `noise_fail`） | 完全一致（**零海洋雪/极浑/暗泥 OOD**） | 无 |
| 优化与训练配方 | 20 轮 / `3,620` 步，`batch=8`，`AdamW(3e-4, 1e-3)`，`son_cls_drop=0.25`，`workers=0` | 完全一致 | 无 |

---

## 3. 实验矩阵与对照设计

### Stage 8A：UXO `Train1445 / Val1531` 3 种子受控探路（`seed 0–2`，共 9 组）

| 臂代号 | 冻结声呐底座 | 门控配置 | 种子 | 直接配对历史对照（同底座同种子） | 核心检验目的 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`w8-b0-sfdqe-nogconf`** | `B0` | `SF-DQE`（关闭 `g_conf`，`g_eff = g_vis`） | `0, 1, 2` | `wave1/w1-1-nogconf`（`d0 68.15%`；OOD 门值 `d5 0.0089 / snow 0.0215 (max 0.0243) / mud 0.0137`） | **主靶心**：直接检验追加 3 维频域后，`g_vis` 自身防海洋雪/暗泥泄露是否显著提升 |
| **`w8-sonaraug-sfdqe`** | `B0-SonarAug` | 完整 `SF-DQE`（含 `g_conf`） | `0, 1, 2` | `wave2-sonaraug-lite/b0-sonaraug-seed{0..2}`（`d0 86.45%`、`cast 86.54%`、`dinf 75.95%`；OOD `d5 0.0049 / snow 0.00007 / mud 0.0000`） | **主线安全**：验证完整版 `d0 / cast`、6 档单调性与 3 档 OOD 零掉点不退化，并同步审计 `g_vis` 分布 |
| **`w8-b0-sfdqe`** | `B0` | 完整 `SF-DQE`（含 `g_conf`） | `0, 1, 2` | `8seed-b8` / `pilot` `B0 + DA-BLOG`（`seed 0–2` `d0 68.15%`；OOD `d5 0.0027 / snow 0.0000 / mud 0.0000`） | **旧表对齐**：与原表 5 `B0` 消融完全齐平，使旧 6 维空域 `DQE-v2` 直接成为新表 5 的 `w/o Freq` 基线 |

- **增强评测日志（零额外训练成本）**：在全部 10 档（`d0..d4, dinf, cast, ood_d5_veil, ood_marine_snow, ood_mud_occlude`）上，除标准 `AP50 / mAP / AP75` 与 `gate_mean (g_eff)` 外，额外统一落盘：
  - `g_eff` 的 `mean / std / p95 / max` 与 `frac(g_eff > 0.05)`；
  - `g_vis` 的 `mean / std / p95 / max` 与 `frac(g_vis > 0.05)`（便于在完整版里也直接透视视觉分支自身的抗骗纯度）；
  - 5090 单卡 `batch=1` 端到端推理延迟与 FPS（对比原 `34.56 ± 6.47 FPS`）。
- **5090 并发排程估算**：3 路并行（每路 3 组 × 20 轮 ≈ `3 × 28 min ≈ 1.4 h`）：
  - Lane 1：`w8-b0-sfdqe-nogconf:0,1,2`
  - Lane 2：`w8-sonaraug-sfdqe:0,1,2`
  - Lane 3：`w8-b0-sfdqe:0,1,2`

### Stage 8B（条件触发 · 可选）：`RGBS50 Val6518` 3 种子复验（本机 WSL RTX 5060 Ti）

- **触发条件**：Stage 8A 过线，或用户明确要求先在真实泄露场景验证。
- **配置**：完全复用 `tools/baselines/run_rgbs50_wave3_lite.py`（冻结 `A0-s11/s23/s37` 与 `Bcam-deg-rgbs50`，12 轮，本机运行，不触碰 `Test6382`），唯一改动为将 `u_iqm`（6 维）替换为完全相同的 9 维 `u_sf_iqm`；直接对照 [rgbs50-lite](../../runs/uxo-sonar-regime-fusion-lite/rgbs50-lite/val6518_3seed_summary.json)，重点观测 `ood_marine_snow`（原均值 `0.0147`、单帧最高 `0.3670`）与 `ood_d5_veil`（原均值 `0.0059`、`full Δ = -0.0855 pp`）的泄露压制效果。

---

## 4. 前置数学自检闸门（全部通过才允许开训）

在启动正式训练前运行 `--selftest-only` 并留证 `runs/uxo-sonar-regime-fusion-lite/wave8-sf-dqe-pilot/selftest.json`，7 项断言必须全部 `True`：
1. **冻结底座零改动**：`B0 / B0-SonarAug / Bcam-deg` 所有参数 `requires_grad == False`，step-0 更新后权重最大差严格为 `0.0`；
2. **定位与前景零扰动**：全网络前向 `ΔBox == 0.0`、`ΔObj == 0.0`；
3. **黑屏与缺相机恒等回退**：`dinf` 全黑图与 `camera_valid=False` 下 `g_vis == 0.0`、`g_eff == 0.0`，检测输出相对纯声呐误差严格 `0.0`；
4. **频域特征物理边界校验**：全黑图 `u_sf_iqm` 9 维全为精确 `0.0`；实帧 `cast` 与 `d0` 的新增 3 维频域特征最大绝对差 `< 0.01`；实帧 `ood_marine_snow` 的 `u_6`（超高频/中频比）严格大于 `d0`、`u_7`（谱斜率）严格小于 `d0`；
5. **参数量与频域梯度流校验**：`trainable_params == 52994`，step-0 反传后 `dqe.base.iqm_proj[0].weight.grad[:, 6:9]`（对应新增 3 维频域通道）有限且范数严格 `> 0`（确认频域通道非死通路）；
6. **缓存/前向等价校验**：训练前向与评估前向数值误差 `== 0.0`；
7. **测试集零读取校验**：`Train1445`（17 录音）与 `Val1531`（19 录音）录音与样本重叠为 `0`，断言未打开任何 `test` 文件，`test_content_read == False`。

---

## 5. 定量判定标准与停止条件（Go / No-Go）

全部判定严格基于 `Val1531`（`seed 0–2` 同种子配对差）：

### 5.1 GO 门槛（需同时满足以下两项）
1. **机制改善门槛（靶心 A：`w8-b0-sfdqe-nogconf` vs `w1-1-nogconf`）**：
   - `ood_marine_snow` 的 3 种子平均门值由 `0.0215` 显著下降至 **`< 0.0080`**（且 **3/3 种子均低于同种子 `w1-1-nogconf`**，3 种子最大值均 `< 0.015`，理想 `< 0.005`）；
   - `ood_d5_veil`（原 `0.0089`）与 `ood_mud_occlude`（原 `0.0137`）的 3 种子平均门值均不恶化且 **`< 0.010`**；
   - `w8-b0-sfdqe-nogconf` 的 `d0 AP50` 相对 `w1-1-nogconf`（`68.15%`）差值 **`≥ -0.50 pp`**。
2. **主线无退化门槛（靶心 B：`w8-sonaraug-sfdqe` vs `wave2-sonaraug-lite`）**：
   - `d0` 与 `cast` 的 3 种子均值 `AP50` 相对 `86.45% / 86.54%` 差值均 **`≥ -0.30 pp`**；
   - `d0 → d1 → d2 → d3 → d4 → dinf` 6 档 `AP50` 均值保持**严格单调递减**，且 `|g(cast) - g(d0)| ≤ 0.010`；
   - 三档 OOD（`ood_d5_veil / ood_marine_snow / ood_mud_occlude`）有效门值均 `< 0.008`，且 `AP50` 相对 `dinf` 掉点均 **`≤ 0.05 pp`**（零掉点）；
   - 推理速度保持 `≥ 30 FPS`（延迟增幅 `< 2 ms/帧`）。

### 5.2 后续分支与严格止损条件
- **判定 GO**：
  1. 补齐 `B0-SonarAug + SF-DQE`（及按论文表 3A/3B 需要补齐 `B0 / C1-zs + SF-DQE`）至完整 8 种子（`seed 0–7`），并可选执行 Stage 8B（`RGBS50` 3 种子复验）；
  2. 论文主文正式将退化感知模块升级为**空频耦合退化质量估计器（`SF-DQE`）**，将原有 6 维纯空域 `DQE-v2` 完整保留于表 5 作为 **`w/o Freq（仅空域 u_iqm）`** 的单变量消融基线，并融入本次零训练径向频谱与相位崩溃机理图；
  3. 仅在全部 8 种子完全冻结定型后，按 `AGENTS.md` 第 7 条对完成模型在 `Test1449` 上执行一次最终记分并如实登记（绝不据测试集回调超参或特征）。
- **判定 NO-GO（立即止损）**：
  - 若 `w8-b0-sfdqe-nogconf` 在 `ood_marine_snow` 门值未能明显压低（均值 `≥ 0.012` 或 `< 2/3` 种子改善），或完整版 `d0 / cast` 出现系统性掉点（`< -0.50 pp` 且 `3/3` 为负）：
  - **立即停止扩 8 种子，不触碰 `Test1449`**；如实登记 3 种子探路结果至 `experiment/results.md` 与 `handoff.md`，论文主方法保持已定型的 8 种子 `DQE-v2`，仅将零训练频谱与相位崩溃诊断作为机理分析写入讨论节。

---

## 6. 实现与上线检查清单（待用户批准后执行）

1. **最小代码变更（不修改既有脚本默认行为，向后兼容）**：
   - 在 `tools/baselines/da_cmold_models.py` 新增 `compute_spatial_freq_iqm_vec`（9 维，保留原 `compute_physical_iqm_vec` 6 维原样不动）；
   - 新建 `tools/baselines/run_uxo_wave8_sf_dqe_pilot.py` 与 `tools/baselines/run_uxo_wave8_5090.sh`（支持 `--selftest-only`、`--arms`、`--seeds`，内置全部 7 项数学自检、逐档 `g_eff` 与 `g_vis` 统计及 `test_content_read = False` 落盘）；
   - 新建 `tools/analysis/summarize_uxo_wave8_val1531.py`（自动对齐历史 `w1-1-nogconf`、`wave2-sonaraug-lite`、`8seed-b8` 计算同种子配对差与 Go/No-Go 判定）。
2. **启动前排程与看板 4 项硬验收**：
   - 检查 5090 当前 GPU 利用率与 `Wave 7` 计划任务状态，确保安全错峰或显存充裕；
   - 通过 Windows 持久计划任务（`UXOWave8SFDQE5090_20261227`，脚本末尾 `wait`）启动 5090 训练；
   - 更新 `dashboard/fusion_camera_probe.py`（同步至 5090）、`dashboard/monitor.py`（注册 `wave8_*` `WAVE_ACTIVE` 与 `regime_patterns`）及 `dashboard/static/app.js`（确认 `canLink("wave8_...") === true` 并跑通 `node --check`）；
   - 重启看板后逐项实测公网 `http://dashboard.example.invalid:8420/api/overview`、`/api/run?id=<TASK_ID>` 与 `/app.js` 全通过后再向用户汇报启动完成。
