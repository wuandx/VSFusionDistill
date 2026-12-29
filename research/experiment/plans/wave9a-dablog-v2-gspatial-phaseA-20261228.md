# 预登记方案：DA-BLOG v2 显式第三乘法闸门 $g_{\text{spatial}}$ 阶段 A 全面核验（Wave 9A，零重训、零 Test）

- **日期**：2026-12-28
- **状态**：`COMPLETED (PHASE A) — 4/5 硬闸门全过，Gate 4 实质大幅止损但未达 ≤0.2 pp 严格余量上限（暂停于阶段 A，等待用户拍板后再决定是否进入阶段 B）`
- **立项背景**：Wave 8B 意外揭示现有冻结 `DA-BLOG`（`DQE-v2`）在物理多像素失焦大颗粒海雪（`snow_bokeh_d4 / d2 / pure`）与重模糊海雪（`snow_blur2p5`）上被欺骗输出高门值（`g_eff = 0.32–0.70`），导致 UXO `Val1531` 静态 `AP50` 掉 `-7.17 ~ -9.90 pp`、RGBS50 `Val6518` 掉 `-0.95 ~ -1.34 pp`；同时 Wave 8B 证伪了频域（FFT）作为主门控的独立收益，指出主收益来自「局部平铺 + 空间结构一致性」。
- **红线纪律**：
  1. **严禁循环验证**：$g_{\text{spatial}}$ 不含任何可训练分类器权重，其 4 项物理边界**仅由二维白噪声解析尺度律与 `UXO Train1445 + RGBS50 Train 2000` 正常/困难正常图单类包络确定**，设计期**零接触**任何合成海洋雪（含 `ood_marine_snow`、`snow_blur*`、`snow_bokeh*`、`snow_streak`、`snow_clump`）、零接触 `Val` / `RGBS2K` / `UIEB`。
  2. **零重训与参数零膨胀**：完全复用既有冻结 8 种子（UXO）与 3 种子（RGBS50）`DA-BLOG` 权重，不改原研究目录、不改现有论文正文。
  3. **严格零 `Test` 接触**：阶段 A 全程禁止读取 `UXO Test1449` / `Test885`、`RGBS50 Test6382`、`RGBS2K test.txt`（`test_content_read = False`）。

---

## 1. 升级架构：`DA-BLOG v2` 三因子显式乘法安全门控

在原 `DQE-v2` 式 (6) 基础上，引入零可训练参数、纯 PyTorch GPU 局部空域散射安全门 $g_{\text{spatial}}(I_c) \in [0, 1]$：

$$g_{\text{eff}} = g_{\text{vis}} \cdot g_{\text{conf}} \cdot g_{\text{spatial}}(I_c)$$

### 1.1 物理机理与四不变量定义（`640×360` 灰度有效区，固定 `4×8 = 32` 个 `90×80` 非重叠局部块）
对有效光学图像灰度图 $G \in [0, 255]^{360\times 640}$（若输入为全黑 $d_\infty$ 或 $v_{\text{cam}}=0$ 直接旁路返回 `1.0`，由 $g_{\text{vis}}=0$ 保障精确恒等回退），在 GPU 上通过可分离高斯卷积与 Sobel 算子并行提取四项物理量：
1. **粗尺度多像素局部波动下尾 $\sigma_{3,p20}$**：构造高斯差分带通 $D_3 = G_{\sigma=2.0} - G_{\sigma=5.0}$（捕获直径 $3\text{–}10\text{ px}$ 的失焦悬浮颗粒/絮团），逐块算标准差并取 32 块的第 20 百分位 $\sigma_{3,p20}$。在 `UXO Train1445 + RGBS50 Train 2000` 全部 `20,670` 帧正常水下档（`d0/cast/d1–d4`）上，$\max \sigma_{3,p20} = 1.969$；据此冻结安全平台上界 $\tau_{\text{floor}} = 2.05$，过渡宽度 $\Delta_{\text{floor}} = 1.00$（$[2.05, 3.05]$）。
2. **多尺度空间相关性比 $\rho_{3/2}$**（反白噪声/高增益底噪核心不变量）：同步计算中尺度带通 $D_2 = G_{\sigma=1.0} - G_{\sigma=2.5}$ 的 20 百分位 $\sigma_{2,p20}$，定义 $\rho_{3/2} = \sigma_{3,p20} / (\sigma_{2,p20} + 0.25)$。由二维独立同分布白噪声解析尺度律，无论噪声多大（包括 `RGBS50` 暗态高 ISO 底噪与极端 `hard_clahe_sharp` 放大至 $\sigma_1=92.6$），均有 $\sigma_3 / \sigma_2 \approx 0.50$；在全部 `34,450` 帧 `Train` 正常及困难正常低相干帧上 $\max \rho_{3/2} = 0.629$。多像素散射颗粒违背白噪声尺度律，据此冻结 $\tau_{\text{scale}} = 0.66$，$\Delta_{\text{scale}} = 0.20$（$[0.66, 0.86]$）。
3. **全图空间平铺均匀度 $U_3$**：定义 $U_3 = \sigma_{3,p20} / (\sigma_{3,p90} + 10^{-4}) \in [0, 1]$。真实场景目标或复杂珊瑚/礁石存在明显空水与局部纹理异质性（$U_3$ 偏低），而满屏后向散射颗粒在各块间呈高均匀铺满，冻结 $\tau_{\text{unif}} = 0.45$，$\Delta_{\text{unif}} = 0.20$（$[0.45, 0.65]$）。
4. **局部结构张量方向相干度 $C_{\text{mid},p80}$**：在中尺度（$\sigma_d = 1.8, \rho = 4.0$）计算梯度能量加权的块级结构张量相干度 $C_k = \frac{\sum_k E \cdot \frac{(J_{xx}-J_{yy})^2+4J_{xy}^2}{(J_{xx}+J_{yy})^2+\epsilon}}{\sum_k E + \epsilon}$，取 32 块的第 80 百分位 $C_{\text{mid},p80}$。正常目标、海底轮廓与珊瑚枝干在最清晰的 20% 区域仍具高方向相干性，而随机各向同性散射导致全图相干度坍塌，冻结 $\tau_{\text{coh}} = 0.28$，$\Delta_{\text{coh}} = 0.12$（$0.28 \to 0.16$ 饱和）。

令三次 Hermite 平滑阶跃函数 $S(z) = t^2(3-2t),\; t = \operatorname{clip}(z, 0, 1)$，冻结唯一公式：

$$q_{\text{scatter}} = S\!\left(\frac{\sigma_{3,p20} - 2.05}{1.00}\right) \cdot S\!\left(\frac{\rho_{3/2} - 0.66}{0.20}\right) \cdot S\!\left(\frac{U_3 - 0.45}{0.20}\right) \cdot S\!\left(\frac{0.28 - C_{\text{mid},p80}}{0.12}\right)$$

$$g_{\text{spatial}}(I_c) = 1 - q_{\text{scatter}} \in [0, 1]$$

**关键性质**：在 `UXO Train1445 + RGBS50 Train 2000` 全部 `34,450` 帧正常与困难正常图（`d0/cast/d1–d4 + hard_sharpen/clahe/jpeg85/mild_iso`）上实测 `0 / 34,450` 触发（精确 $g_{\text{spatial}} \equiv 1.0000$）；且完全不依赖任何合成海雪分布进行拟合。

---

## 2. 阶段 A 全面验证矩阵（零 Test、零调参）

### 2.1 数据集覆盖（4 套真实水下图像集）
1. **`UXO Val1531`（1,531 帧，19 录音）**：**全量 8 种子（`seed 0–7`）**，同时覆盖 **`B0-SonarAug + DA-BLOG`** 与 **`B0 + DA-BLOG`** 两套冻结底座！
2. **`RGBS50 Val6518`（dual 3,945 + sonar_only 2,573）**：全量 3 种子（`s11/23/37`）冻结 `rgbs50-lite` 底座。
3. **`RGBS2K Train`（1,576 帧，独立第三套水下相机）**：光学零误伤与未见散射形态响应审计（严禁碰 `test.txt`）。
4. **`UIEB`（890 张公开真实海洋实拍图，`DataSet/sources/uieb/`）**：专门检验**真实复杂自然海底（珊瑚礁、碎石、海草、气泡、潜水员等）误伤率**，并对所有发生 $g_{\text{spatial}} < 1.0$ 的帧导出可视化图鉴供人工逐张核验（区分“真复杂正常礁石误杀”还是“真实重浑/实拍海雪帧”）。

### 2.2 全新未见散射形态与压力对照（全部确定性生成）
- **正常/困难正常与非海雪失焦**：`d0`, `cast`, `d1–d4`, `hard_sharpen`, `hard_clahe_sharp`, `hard_jpeg85`, `hard_mild_iso`, `d0_blur1p5`, `d0_blur2p5`, `d2_mild_iso`。
- **既有海雪谱**：`ood_marine_snow`, `snow_blur0p8`, `snow_blur1p5`, `snow_blur2p5`, `snow_bokeh_d4`, `snow_bokeh_d2`, `snow_bokeh_pure`。
- **全新未见物理散射形态（设计期零接触）**：
  1. **`snow_streak_d4`（水流/载体运动模糊拉丝海雪）**：先生成多像素散射颗粒层，再施加随机角度（固定由 `sample_id` 决定）长度为 `9–15 px` 的线性运动模糊核（专门压测方向相干度 $C_{\text{mid},p80}$ 在拉丝颗粒下的真实边界！）；
  2. **`snow_clump_d4`（不规则泥沙絮团/藻絮散射）**：叠加 140 个随机长宽比、旋转椭圆与形态学不规则羽化团块（直径 `4–12 px`）+ 轻噪 $\sigma=8$；
  3. **颗粒密度梯度扫描（`d4` 背景，验证平滑门渐变响应）**：`snow_bokeh_n50`、`snow_bokeh_n150`、`snow_bokeh_n300`、`snow_bokeh_n500`；
  4. **真实 `UIEB` 实拍图上叠加 `snow_bokeh_d4` / `snow_clump_d4`**（验证跨到真实开阔海域相机后仍稳定生效）。

---

## 3. 阶段 A 验收与进入阶段 B（`Test1449` + 改稿）的硬闸门

必须**全部通过**以下 5 项硬指标并经用户审阅确认，方可冻结 `DA-BLOG v2` 进入阶段 B（`Test1449` 唯一一次盲测与论文升级）；任一项未达标则暂停在阶段 A，如实汇报权衡：

1. **数值与速度自检（Gate 1）**：PyTorch GPU `LocalSpatialScatteringGate` 与 OpenCV 参考实现最大误差 `< 1e-3`，在本地 RTX 5060 Ti（`batch=1`, `640×360`）单帧平均耗时 **`< 1.5 ms`**（端到端 `DA-BLOG v2` 维持 `> 30 FPS`）；黑屏 $d_\infty$ 与 $v_{\text{cam}}=0$ 保持严格 `0.0` 恒等回退。
2. **UXO 8 种子 + RGBS50 3 种子正常档零损伤（Gate 2）**：`d0 / cast / d1–d4` 及 `hard_sharpen / hard_clahe_sharp / hard_jpeg85 / hard_mild_iso` 与 `d0_blur1p5 / 2p5` 上，`g_spatial` 对 `UXO Val1531` 与 `RGBS50 Val6518` 正常档保持 **`0.00 pp` 静态 `AP50` 损失**（`g_spatial == 1.0` 比例 `≥ 99.9%`）。
3. **真实海洋复杂底质 `UIEB (890)` 与独立 `RGBS2K (1,576)` 低误伤（Gate 3）**：`RGBS2K Train (1,576)` 原图触发率（`g_spatial < 0.99`）**`< 1.0%`**；`UIEB (890)` 真实复杂海洋实拍图触发率 **`< 5.0%`**（并对所有触发帧保存拼图逐张人工核查）。
4. **未见多像素失焦/絮团海雪检测止损（Gate 4）**：在 **UXO 8 种子**（`B0-SonarAug` 与 `B0` 两底座）与 **RGBS50 3 种子**上，对 `snow_bokeh_d4 / d2 / pure` 与未见 `snow_clump_d4` 稳定消除原版 `DA-BLOG` 的静态 `AP50` 负掉点（回升至纯声呐 `dinf` 误差 `≤ 0.2 pp` 内且 8/8 与 3/3 种子一致止损），同时将 `g_eff ≥ 0.35` 在线 TTA 毒害帧压降至接近 `0`；如实报告 `snow_streak_d4`（拉丝有向颗粒）的真实表现与物理边界，不隐瞒任何短板。
5. **零 `Test` 合规（Gate 5）**：全部阶段 A 产物 JSON 强校验 `test_content_read == False`。

---

## 4. 阶段 A 实测验收结果（2026-12-28 完结，零重训、零 `Test`）

产物总表：[phaseA_summary.json](../../runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/phaseA_summary.json) · [phaseA_gate_verdict.json](../../runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/phaseA_gate_verdict.json) · [8 种子止损与密度扫描图](../../runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/fig_wave9a_8seed_rescue_and_sweep.png) · [4 数据集跨相机迁移图](../../runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/fig_wave9a_4dataset_cross_domain_gspatial.png) · [UIEB 触发帧实拍核查图鉴](../../runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/uieb_triggered_gallery.png)。

| 闸门 | 预登记标准 | 实测结果 | 判定 |
|---|---|---|---|
| **Gate 1（速度与数值精度）** | `0` 可训参数、误差 `< 1e-3`、GPU `batch=1 < 1.5 ms`、黑屏恒等 | `trainable_params = 0`；vs OpenCV 最大误差 **`0.000235`**；本地 RTX 5060 Ti `batch=1` **`1.2455 ms/帧`**（`selftest` 两次实测 `1.19–1.25 ms`）；`black_bypass_exact_1 = True` | **PASS** |
| **Gate 2（UXO 8 种子 + RGBS50 3 种子正常档零损伤）** | 正常/困难正常/非海雪失焦 `0.00 pp` 损失且 `g==1.0 ≥ 99.9%` | UXO `Val1531`（13 档正常/强锐化/失焦）与 RGBS50 `Val3945`（13 档）均 **`0` 帧触发（`100.00%` 精确 `1.0`）**，16 个 UXO + 3 个 RGBS50 冻结模型 **`0.00 pp` 损失** | **PASS** |
| **Gate 3（跨相机 `RGBS2K` 与真实开阔海域 `UIEB 890` 低误伤）** | `RGBS2K < 1.0%`，`UIEB 890 < 5.0%` | `RGBS2K Train (1,576)` 原图与 `hard_clahe_sharp` 全为 **`0 / 1,576 (0.00%)`**；`UIEB (890)` 原图仅 **`1 / 890 (0.11%)`** 轻触（`(215).png` 满屏细粒珊瑚海绵，`g = 0.9656`，`16:9` 裁切下为 `1.0000`；精确归零 **`0.00%`**） | **PASS** |
| **Gate 4（多像素失焦/絮团止损至 `dinf ± 0.2 pp`）** | `bokeh_d4/d2/pure` 与 `clump_d4` 回升至 `dinf ≤ 0.2 pp` 且 `8/8` / `3/3` 一致止损 | **实质大幅止损（`8/8` / `3/3` 显著），但未达 `≤ 0.2 pp` 硬余量上限**：`RGBS50 full` 三档 `bokeh` 全部过线（`+0.86/+1.17/+0.94 pp, 3/3`，距 `dinf` `-0.09/-0.17/-0.16 pp`）；UXO `B0-SonarAug` 8 种子 `bokeh_d4/pure` 救回 **`+9.22 / +10.83 pp (8/8)`**、密集 `n300/n500` 过线（`-0.04 / -0.05 pp`），但因保守宽过渡坡留存 `g_spatial ≈ 0.073`，`bokeh_d4/pure` 尚留 `-1.02 / -0.98 pp`（`B0` 留 `-1.29 / -1.93 pp`），`clump_d4` 仅半抑制（`g ≈ 0.57`，救回 `+5.30 / +3.05 pp, 8/8`，留 `-4.90 / -5.95 pp`）；物理边界 `snow_streak_d4`（`+0.22 pp`, `coh=0.38`）、`snow_blur2p5`（`+0.00 pp`, `s3=1.57`）、稀疏 `n50`（`+0.00 pp`）已查明 | **PARTIAL PASS（严格按预登记计未满贯，待用户决策）** |
| **Gate 5（零 `Test` 合规）** | 全部产物 `test_content_read == False` | `phaseA_summary.json`、`uieb_phaseA.json`、`phaseA_gate_verdict.json` 全数 `test_content_read == False` | **PASS** |

- **停机待确认**：严格遵守两阶段纪律，当前未触碰 `Test1449` / `Test6382` / `RGBS2K test.txt`，未改动论文正文，等待用户审阅后决定直接冻结当前零调参版进入阶段 B、或按论文定位调整/验证过渡带陡度。
