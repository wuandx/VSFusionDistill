# 预登记方案：空频联合判断独立复核与局部平铺空域/频域归因对照（Wave 8B，零训练）

- **日期**：2026-12-28
- **状态**：`COMPLETED — NO-GO（频域 FFT 未达主门槛，局部平铺纯空域 R3 已独立解决模糊/失焦海雪；零训练、零 Test、未改冻结模型与论文）`
- **承接基线**：
  - Wave 8A 复核与单比值反例：[experiment/archive/uxo-wave8a-frequency-audit/README.md](../archive/uxo-wave8a-frequency-audit/README.md)
  - Codex 空频联合门控复核：[experiment/archive/uxo-wave8a-frequency-audit/joint-gate/README.md](../archive/uxo-wave8a-frequency-audit/joint-gate/README.md)
- **执行红线**：
  - **零训练**：不更新任何模型权重，不修改现有 `DA-BLOG` 8 种子（UXO）或 3 种子（RGBS50）冻结模型，不修改原研究目录 `D:\agent_workspace\水下\声呐目标检测` 与论文正文。
  - **严格零 Test 接触**：不读取、不评测 `UXO Test1449` / `Test885`、`RGBS50 Test6382`、`RGBS2K test.txt`；所有脚本强制输出 `test_content_read = False` 并断言 `sample_id` 零重叠。
  - **严禁事后看验证集调阈值**：Codex 联合判断（$\sigma_L \ge 25.5 \land r \ge \log_{10} 2$）保持原参数原封不动盲测；所有新建的局部纯空域与局部频域组合规则，其标准化参数与操作阈值**仅在 `Train` 划分上标定后冻结**，再在未见的 `Val` 与独立第三套 `RGBS2K Train` 上一次评估。

---

## 1. 研究目的与待回答的三个核心问题

针对 Codex 复核（2026-12-27 23:54）留下的三个未决科学问题，本方案设计严格防泄漏的零训练归因实验：

1. **Q1（复核 Codex 事后联合判断）**：Codex 的保守联合判断（$\sigma_L \ge 25.5 \land r \ge \log_{10} 2$）与单用 Laplacian（$\sigma_L \ge 25.5$）在**独立第三套水下实拍集 `RGBS2K Train (1,576)`** 与**强纹理/锐化困难正常图**上，是否仍做到正常图零误伤？两者是否会出现分歧（即全局 FFT 能否在强纹理正常图上帮 Laplacian 挡住误杀）？
2. **Q2（局部平铺与空间结构一致性）**：引入“局部切块平铺均匀度 + 空间结构方向一致性”后，能否在不伤正常图（含 `RGBS50 uuv9`、`RGBS2K`、强纹理困难正常图）的前提下，有效拦住**模糊后的海雪（`snow_blur1p5`、模糊半径扫频 $\sigma\in\{0.8, 1.5, 2.5\}$）**与**物理真实感多像素失焦大颗粒海雪**？同时核查冻结 `DA-BLOG`（`g_vis · g_conf`）在这些模糊/失焦海雪上的**真实 `g_eff` 泄漏与在线 TTA 触发率（`g_eff ≥ 0.35`）**。
3. **Q3（隔离频域 FFT 的独立贡献）**：在完全相同的局部切块网格上，把“**局部平铺纯空域（多尺度 DoG/Laplacian 块均匀度 + 结构张量方向相干度，零 FFT）**”与“**局部平铺 FFT（块级多频带能量比/谱曲率 + 2D 频谱角度各向同性）**”及“**局部空频联合**”同台对照，在**相同未见正常图误伤率（FPR = 0% 与 FPR = 1%）**下，检验 **FFT 相对同级纯空域是否真的存在独立净增益**。

---

## 2. 数据划分与防泄漏协议

### 2.1 标定集（仅用于新方法特征标准化、线性权重拟合与操作点冻结）
- **`UXO Train1445`**：`recording-pairs-sonar-regime-20261212/train.txt` 全部 1,445 张 640×360 相机图。
- **`RGBS50 Train` 分层抽样（`2,000` 帧）**：从 `DataSet/sources/rgbs50/train-camera.jsonl`（12,330 帧，已缓存于 `train_cam_640.npy`）按序列等距确定性抽样 2,000 帧（覆盖全部训练序列，与 `Val6518` 序列/样本零重叠）。
- 标定总计 `3,445` 张训练期底图，不接触 `UXO Val1531`、`RGBS50 Val6518` 或 `RGBS2K`。

### 2.2 未见评测集（零调参盲测）
1. **`UXO Val1531`**：`val.txt` 全部 1,531 帧（19 条录音，640×360）。
2. **`RGBS50 Val6518` 双可见子集**：按 `val.jsonl` 关联 `val-camera.jsonl` 精确 3,945 帧（10 条序列，复用已核验 SHA-256 的 `val_cam_640.npy` 与 `val_cam_summary_10lv.pt`）；其余 2,573 帧纯声呐保持原零门值。
3. **`RGBS2K Train`（第三套独立水下光学集）**：官方 `train.txt` 全部 1,576 帧（`RGBS2K/RGB/Imgs/{sid}_RGB.png`，1920×1080 按与 `RGBS50` 一致的 `cv2.INTER_LINEAR` 缩放至 `640×360`；严禁读取 `test.txt`）。

---

## 3. 退化与困难正常图压力谱（全部由 `sample_id` CRC32 确定性生成）

### 3.1 正常/可用光学类（负例：期望不被拦截）
- **标准水下 6 档**（对 UXO Val、RGBS50 Val、RGBS2K Train 全量计算）：`d0`, `cast`, `d1`, `d2`, `d3`, `d4`（复用 `da_cmold_phase2.degrade_any_bgr(..., seed=0)`）。
- **困难正常图压力对照**（均作用于 `d0`，目标仍清晰可见，用于检验对锐化/高增益/强纹理/压缩的防误杀能力）：
  - `hard_sharpen`：非锐化掩模 `clip(img + 1.5 * (img - GaussianBlur(img, sigma=1.2)), 0, 255)`，放大真实轮廓边缘响应；
  - `hard_clahe_sharp`：Lab 亮度通道 CLAHE（`clipLimit=4.0, tileGridSize=(8,8)`）叠加轻锐化（`amount=1.0, sigma=1.0`），模拟水下高增益/自动增强相机；
  - `hard_jpeg85`：JPEG 质量 85 编码解码往返（对齐 Codex）；
  - `hard_mild_iso`：`d0 + N(0, 10^2)` 轻度高感光度传感器底噪（无散射颗粒、目标清晰可见）。

### 3.2 待拦截海雪/颗粒退化类（正例）
- **Codex 4 项精确对齐对照**（逐像素对齐 `experiment/archive/uxo-wave8a-frequency-audit/replay.zip` 的 `controls()`）：
  - `ood_marine_snow`：`d4` + `N(0, 35^2)` + `2%` 单像素亮斑；
  - `d4_gauss_only`：`d4` + `N(0, 35^2)`；
  - `d4_dots_only`：`d4` + `2%` 单像素亮斑；
  - `snow_blur1p5`：`GaussianBlur(ood_marine_snow, sigma=1.5)`。
- **模糊半径扫频**：
  - `snow_blur0p8`：`GaussianBlur(ood_marine_snow, sigma=0.8)`；
  - `snow_blur2p5`：`GaussianBlur(ood_marine_snow, sigma=2.5)`。
- **物理真实感多像素失焦大颗粒海雪**（模拟近距补光下铺满画面的多像素散射光斑，按 `sample_id` CRC32 确定性生成）：
  - `snow_bokeh_d4`：在 `d4` 浑水底图上叠加 220 颗随机均匀分布的柔化散射光斑（半径均匀采自 `1.8–4.5 px`，高斯羽化、蓝绿偏色亮度 `170–245`）+ 适度传感器底噪 `N(0, 12^2)`；
  - `snow_bokeh_d2`：在**中度浑水 `d2`** 底图上叠加同款多像素柔化散射光斑 + `N(0, 12^2)`（关键风险测试：检验轻/中浑背景下失焦海雪是否会骗过现有 `DQE-v2` 产生高 `g_eff` 泄漏）；
  - `snow_bokeh_pure`：在 `d4` 底图上仅叠加 260 颗多像素柔化散射光斑（半径 `2.0–5.0 px`，**零像素级高斯白噪**），专门检验无单像素噪点时的模糊大颗粒识别。

---

## 4. 四阶归因对照设计（同一 `640×360` 灰度输入、同一 `4×8 = 32` 块 `90×80` 局部网格）

1. **Rung 1 · 全局纯空域基线（`Global Laplacian`）**：
   - `R1_lap_cont`：$\sigma_L = \sqrt{\operatorname{Var}(\Delta I_{640\times 360})/20}$；
   - `R1_lap_codex255`：Codex 冻结硬规则 $\sigma_L \ge 25.5$。
2. **Rung 2 · 全局空频联合基线（`Codex Global Joint`）**：
   - `R2_codex_hard`：Codex 冻结保守联合判断 $\sigma_L \ge 25.5 \land r \ge \log_{10} 2$；
   - `R2_codex_soft`：Codex 冻结平滑联合门 $q = S(r/\log_{10} 2)\cdot S((\sigma_L/255-0.05)/0.05)$；
   - `R2_global_joint_cal`：仅用 `Train` 标定的全局空频组合（$\sigma_L, r, \alpha$）。
3. **Rung 3 · 局部平铺纯空域结构一致性（`Local Spatial-Only`，零 FFT）**：
   - 在 `640×360` 灰度图切分的 `4×8 = 32` 个 `90×80` 局部块上提取纯空域特征：
     - **多尺度局部颗粒/波动强度及平铺下尾（Floor）与均匀度**：细尺度 Laplacian $\sigma_{1,k}$、中尺度 DoG（$\sigma=1.0\text{ vs }2.5$）$\sigma_{2,k}$、粗斑块 DoG（$\sigma=2.0\text{ vs }5.0$）$\sigma_{3,k}$ 的 `p20` 下尾、`median` 及平铺均匀度 `p20 / (p90 + ε)`；以及尺度比 `log10(median(σ2)/(median(σ3)+ε))`、`log10(median(σ1)/(median(σ2)+ε))`；
     - **多尺度结构张量方向相干度（Structure Tensor Coherence）**：分别在细尺度（$\sigma_d=0.8, \rho=2.5$）与中尺度（$\sigma_d=1.8, \rho=4.0$）计算梯度能量加权的局部方向相干度 $C_k = \frac{(J_{xx}-J_{yy})^2+4J_{xy}^2}{(J_{xx}+J_{yy})^2+\epsilon}$，取全图块级 `median`、`p80`（正常物体即使在少量块也有高方向相干边缘，而铺满全图的各向同性海雪块级方向相干度普遍坍塌）与**平铺无结构能量项**（`p20_energy × (1 - p80_coherence)`）。
4. **Rung 4 · 局部平铺频域一致性与空频联合（`Local FFT-Only` & `Local Spatial+FFT`）**：
   - 在完全相同的 `4×8 = 32` 个 `90×80` 局部块（2D Hann 窗、去直流）上做块级 2D-rFFT，提取：
     - **4 频带块级能量比与谱曲率**：划分 `low (0.015,0.06]`、`mid (0.06,0.18]`、`high (0.18,0.32]`、`ultra (0.32,0.50]`，计算每块的 `r_um = log10(E_ultra/E_mid)`、`r_ml = log10(E_mid/E_low)`、`r_hl = log10(E_high/E_low)`、局部 $1/f^\alpha$ 谱斜率 $\alpha_k$、中频隆起曲率 `bump_k = log10(E_mid) - 0.5*(log10(E_low) + log10(E_ultra))`，并汇总 32 块的 `p20` 平铺下尾、`median` 与块间均匀度；
     - **块级 2D 频谱角度各向同性（Angular Spectral Entropy）**：在 `0.05 < f <= 0.30` 环带按 8 个角度扇区计算归一化角谱熵 $H_{\text{ang},k} \in [0, 1]$ 的 `p20` / `median`（各向同性雪/模糊雪接近 1，有向物体轮廓明显偏低）。
   - 同时构建三套同复杂度、同 `Train` 标定流程的分类/门控打分器（标准化 + 正则化 Logistic 回归，分别针对两类任务客观评估：① 全海雪谱联合拦截；② 仅模糊/失焦海雪专项拦截），并给出完全无参的单特征 `AUROC` 与 `TPR@0%FPR`：
     - `R3_spatial_only`（仅 Rung 3 局部纯空域特征，零 FFT）
     - `R4_fft_only`（仅 Rung 4 局部 FFT 特征，零空域结构张量）
     - `R4_spatial_plus_fft`（Rung 3 + Rung 4 联合）
   - 标定红线：在 `Train` 集上分别用两种严格口径锁定冻结阈值——
     - **极保守口径 `T_zero`**：在 `Train` 全部 `d0/cast/d1–d4 + hard_sharpen + hard_clahe_sharp + hard_jpeg85 + hard_mild_iso` 上保持 **0% 误伤**（取 `Train` 正常最大分值加微余量）；
     - **1% 容差口径 `T_1pct`**：在 `Train` 全部正常 + 困难正常图上固定 `FPR = 1%` 的操作点；
     - 同时在未见评测集上额外报告 **同实测未见正常 FPR（0% 与 1%）下的直接拦截率（TPR@0%FPR、TPR@1%FPR）与 AUROC**，彻底排除阈值迁移漂移对比较的干扰。

---

## 5. 两段式评测终点与 Go/No-Go 判定红线

### 阶段 1（全量执行，零训练）
1. **Codex 联合判断独立复核**：输出 `R1_lap_codex255` vs `R2_codex_hard` vs `R2_codex_soft` 在 `UXO Val1531`、`RGBS50 Val6518`、独立 `RGBS2K Train` 及 4 项困难正常图上的误伤帧数与两者分歧帧数。
2. **4 阶归因对照表与频域独立贡献检验**：在三套未见数据集 + 困难正常图 + 全部 9 种海雪/模糊海雪上，报告 `R1`、`R2`、`R3_spatial_only`、`R4_fft_only`、`R4_spatial_plus_fft` 的：
   - 正常档（`d0/cast/d1–d4`）误伤率、`hard_*` 困难正常图误伤率；
   - 各类海雪（原合成雪、`snow_blur0p8/1p5/2p5`、`snow_bokeh_d4/d2/pure`、`d4_gauss_only`、`d4_dots_only`）的 `AUROC`、`TPR@0%FPR`、`TPR@1%FPR` 及 `Train` 冻结阈值 `T_zero / T_1pct` 的实测命中率；
   - 显式计算净增益 `Δ(R2 − R1)` 与 `Δ(R4_spatial_plus_fft − R3_spatial_only)` 及 `Δ(R4_fft_only − R3_spatial_only)`，附单帧耗时（ms/frame）。
3. **冻结 `DA-BLOG` 真实门值泄漏与在线 TTA 风险实测**：用本地冻结权重（UXO `wave2-sonaraug-lite` 3 种子 + `8seed-b8` 3 种子；RGBS50 `rgbs50-lite` 3 种子 `s11/23/37`）在全部新增海雪（含 `snow_blur1p5`、`snow_blur0p8`、`snow_bokeh_d4/d2/pure`）与困难正常图上实测真实 `g_vis`、`g_conf`、`g_eff` 均值/最大值及触发在线 TTA 阈值 `g_eff ≥ 0.35` 的帧数，确认哪些模糊海雪存在真实泄漏风险，以及施加门控前后的实际泄漏变化。

### 阶段 2（条件触发，零训练）
- 只要阶段 1 中出现以下任一情形，立即在本机 RTX 5060 Ti 补跑冻结权重下的**静态 pooled COCOeval `AP50 / mAP@[.5:.95]`**（及在线 TTA 毒害更新数核查）：
  1. 任意候选门控对 `UXO Val1531` 或 `RGBS50 Val6518` 的 `d0/cast/d1–d4` 发生 `> 0` 帧正门值改动（核实实际 AP 损失，不靠门值猜测）；
  2. 任意模糊/失焦海雪在冻结 `DA-BLOG` 上存在真实 `g_eff` 泄漏（`mean g_eff > 0.01` 或 `g_eff ≥ 0.35` 帧数 `> 0`）且候选门控能压低该泄漏（核实实际检测止损与在线 TTA 零毒害收益）。

### Go / No-Go 判定与停止条件
- **频域独立贡献成立（`GO`）**：须同时满足：
  1. 在三套未见正常图（`UXO Val1531` + `RGBS50 Val6518` + `RGBS2K Train` 的 `d0/cast/d1–d4`）上达到零误伤（或在同极低 `FPR ≤ 0.5%` 口径下静态 `d0 AP50` 零掉点）；
  2. 相对同级纯空域基线（`R2` 相对 `R1`，或 `R4_spatial_plus_fft` 相对 `R3_spatial_only`），加入 FFT 在困难正常图防误拦或模糊/失焦海雪拦截上带来清晰净增益（`ΔTPR ≥ +10 pp` 或显著降低真实 `DA-BLOG` 门值/检测泄漏）。
- **止损退出（`NO-GO`）**：若全局/局部纯空域已打平或超过 FFT（净增益 `< +10 pp` 或被纯空域复现），或模糊海雪在 `DQE-v2` 下本无显著泄漏、FFT 无独立收益，则停止频域门控模块研发，不改主方法，仅保留诊断数据与图表供论文机理讨论。
- **无论结果正负，严禁根据本轮结果继续调参重扫。**

---

## 6. 产物落位
- 预登记方案：[experiment/plans/wave8b-local-spatial-freq-audit-20261228.md](wave8b-local-spatial-freq-audit-20261228.md)
- 执行脚本：[tools/analysis/audit_wave8b_local_spatial_freq.py](../../tools/analysis/audit_wave8b_local_spatial_freq.py)（阶段 1 特征 + 标定 + 冻结 `DA-BLOG` 门值）及条件阶段 2 静态 COCOeval 复算脚本
- 实测结果与图表：`runs/uxo-sonar-regime-fusion-lite/wave8b-local-sf-audit/`（含 `stage1_summary.json`、`stage1_dqe_leakage.json`、条件 `stage2_detection.json`、对比分布图与归因图）
- 结束时同步更新 `tools/analysis/README.md`、`experiment/results.md` 与 `handoff.md`。
