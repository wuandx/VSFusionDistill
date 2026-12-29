# 第 2 步（Wave 6）完整预登记方案：`DA-BLOG` 驱动的退化门控测试时在线自蒸馏（`Online TTA-KD`）

> **实验代号**：`UXO-Wave6-DABLOG-Online-TTA-KD`  
> **所属路线**：[2026-12-18 连续落地路线图](README.md) → 第 2 步（零标注在线适应探路 / 下一篇独立主打论文方向）  
> **状态**：预登记完成，未启动运行  
> **协议红线**：严格遵守 `AGENTS.md` 硬规矩。原研究目录只读；全程仅在 `Val1531`（19 条录音）上执行零标注测试时适应探路，**严禁读取 `Test1449`**；适应阶段严禁接触任何验证集真值标签（GT 仅用于后 60% 评测段的离线 COCOeval 打分）。

---

## 一、研究目的与差异化定位

真实水下机器人作业具有强**时间连续性**：AUV/ROV 先在清水或中低浊度水域遇到未见声呐外观域（如 `gray_fog`、`floor_ellipse`），此时光学相机清晰，`DA-BLOG` 可给出高置信度翻正类别；几秒后机器人潜入浑水、贴底扬沙或关闭照明（全黑 `dinf`），相机彻底失效。

现有声光融合方法（包括 2026-12-16 的 `PGFDet` 与我方静态 `DA-BLOG`）均为**无状态单帧推理**——一旦进入黑水，声呐模型立刻跌回未适应前的纯声呐下界（`Val1531` 上 `B0-SonarAug` 全黑 `76.22%` vs 清水 `DA-BLOG` `86.17%`，存在 **`+9.95` pp** 的真实可回收记忆缺口；无增强 `B0` 底座上该缺口高达 **`+17.45` pp**）。

本实验直接验证一个几乎零撞车、且直击 `PGFDet` 公开承认的“单帧物理极限”短板的核心假说：
> **以 `DQE-v2` 的有效门值 $g_{\text{eff}}$ 作为测试时在线自蒸馏（Online TTA-KD）的“防毒害闸门”——仅在清水高信任帧（$g_{\text{eff}} \ge \tau_{\text{tta}}$）用冻结 `DA-BLOG` 翻正后的同坐标声呐类别 logits 在线微调声呐分类头极少量参数，使声呐“记住”刚遇到的未见外观域；一旦进入全黑或遭遇高频海洋雪/极浑面纱（$g_{\text{eff}} < \tau_{\text{tta}}$），严格跳过更新、零污染。**

---

## 二、时序评测协议（基于 `Val1531` 真实帧号序列，零新标注）

已核验 `DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212/val.txt` 与 `recordings.csv`：`Val1531` 包含 **19 条录音（1,531 对）**，每条录音 51–85 帧，样本 ID 末尾帧号严格递增（如 `0622 → 1335`），天然构成时间流：
- **训练见过档**：5 条录音（402 帧：`clean_arc` ×2、`bright_large` ×2、`clean_bright` ×1）；
- **训练未见档**：**14 条录音（1,129 帧）**，含 `gray_fog` ×6（502 帧）、`floor_ellipse` ×3（246 帧）、`multipath_stripe` ×2（165 帧）、`heavy_stripe` ×2（165 帧）、`fence_stripe` ×1（51 帧）。

### 2.1 录音内时间切分（前 40% 适应段 → 后 60% 全黑评测段）
对每条录音 $r$ 按帧号严格升序切分：
- **前 40% 适应段 $\mathcal{S}_r^{\text{adapt}}$**（约 20–34 帧/录音，19 条合计 ~612 帧）：逐帧输入 `(sonar, camera)`，**严禁输入任何 GT**，由在线自蒸馏逻辑决定是否更新参数；
- **后 60% 全黑评测段 $\mathcal{S}_r^{\text{eval}}$**（约 31–51 帧/录音，19 条合计 ~919 帧，其中未见档 ~678 帧）：相机输入强制设为**全黑 `dinf`（$v_{\text{cam}}=0$）**，关闭更新，以纯声呐模式推理并按 pooled COCOeval 统一记分。

### 2.2 两种部署形态 × 两种压力场景
1. **Episodic TTA（逐录音独立重置，主评测）**：每条录音开始前重置声呐分类头至初始权重 $\theta_0$，检验单次作业潜入黑水后的即时记忆收益；
2. **Continual TTA（跨录音连续流，防遗忘评测）**：不重置权重，按正序及 3 个随机录音置换序连续流过全部 19 条录音（每条前 40% 适应、后 60% 全黑评测），检验跨声呐外观域切换时是否发生灾难性遗忘或参数漂移；
3. **场景 A（清水→黑水记忆检验）**：前 40% 喂清水 `d0` 相机 → 后 60% 全黑 `dinf`；
4. **场景 B（海洋雪/极浑防毒害压力测试）**：前 40% 喂零训练域外失效 **`ood_marine_snow`**（及 **`ood_d5_veil`**）→ 后 60% 全黑 `dinf`，检验高频噪点/白雾是否污染声呐权重。

---

## 三、方法设计：`DQE-v2` 门控在线自蒸馏（`DQE-Online-TTA-KD`）

100% 复用现成已完训的 `B0-SonarAug + DA-BLOG`（`seed 0–2`）与 `B0 + DA-BLOG`（`seed 0–2`，作为大缺口对照）权重，**零预训练重跑**。

### 3.1 极小可更新参数集（数学锁死 $\Delta\text{Box}\equiv 0,\; \Delta\text{Obj}\equiv 0$）
- **严格冻结**：声呐 Backbone、PAFPN Neck、回归头（`multi_level_conv_reg`）、前景头（`multi_level_conv_obj`）、以及整套冻结教师快照（`Bcam-deg-regime` + `DQE-v2` + `BayesianLogOddsGate` + 初始声呐权重 $\theta_0$）。
- **仅允许在线更新**：声呐解耦头分类分支末端 `multi_level_conv_cls`（默认方案 A，参数量 $< 0.05\%$，天然保证声呐边界框与前景置信度严格零改动，绝不制造背景假框）。若方案 A 收益不足，单变量诊断备选仅放开 `multi_level_cls_convs` BN 仿射参数。

### 3.2 防毒害硬闸门 + 锚定正则更新规则
对适应段第 $t$ 帧：
1. 用**固定不变的初始教师快照 `DA-BLOG(θ₀)`** 前向一次（绝不用已漂移学生充当教师，杜绝自我强化崩溃），获得：
   - 有效信任门值 $g_{\text{eff}}(t) \in [0, 1]$；
   - 翻正后的目标类别 logits $\tilde{\mathbf{c}}_T^{(l)}(t)$ 与初始前景概率 $p_{0,\text{obj}}^{(l)}(i,j) = \sigma(o_0^{(l)}(i,j))$。
2. **硬闸门判定**：
   - 若 $g_{\text{eff}}(t) < \tau_{\text{tta}}$（默认 $\tau_{\text{tta}} = 0.35$，远高于三档 OOD 实测上限 `0.0056`，且低于清水均值 `~0.64`），**严格跳过反传（0 次更新）**；
   - 仅当 $g_{\text{eff}}(t) \ge \tau_{\text{tta}}$ 且存在高置信前景格点（$p_{0,\text{obj}}^{(l)}(i,j) \ge 0.25$）时，对当前可更新分类头 $\theta_{\text{cls}}$ 执行 1 步 Adam 更新（$\eta = 1\times 10^{-3}$）：
     $$\mathcal{L}_{\text{TTA}}(t) = g_{\text{eff}}(t) \cdot \mathcal{L}_{\text{cls-Z}}\!\left(\mathbf{c}_S^{(l)}(t),\; \tilde{\mathbf{c}}_T^{(l)}(t);\; M_0^{(l)}\right) + \lambda_{\text{anchor}} \left\|\theta_{\text{cls}} - \theta_{\text{cls}}^{(0)}\right\|_2^2$$
   - 其中 $M_0^{(l)} = p_{0,\text{obj}}^{(l)} \cdot \mathbb{I}[p_{0,\text{obj}}^{(l)} \ge 0.25]$，锚定权重 $\lambda_{\text{anchor}} = 0.1$ 防止长时间连续流遗忘见过档。

---

## 四、5 组严格对照矩阵（`seed 0–2`，单卡 <10 分钟出全量结果）

在 `B0-SonarAug`（主底座）与 `B0`（大缺口对照）上，统一在后 60% 全黑评测段 $\bigcup_r \mathcal{S}_r^{\text{eval}}$ 报告：

| 臂名 | 适应段规则 | 场景 A（清水→黑水）预期 | 场景 B（海洋雪/极浑→黑水）预期 |
| :--- | :--- | :--- | :--- |
| **1. `Frozen-Base`**（下界） | 不适应，纯声呐测后 60% | 纯声呐黑水基准 | 纯声呐黑水基准 |
| **2. `Ungated-TTA`**（无门控消融） | 去掉 `DQE-v2` 闸门（强制 $g_{\text{eff}}\equiv 1$） | 清水段有涨点 | **海洋雪/白雾下掉点（证毒害）** |
| **3. `NoAnchor-TTA`**（无锚定消融） | 有 `DQE-v2` 闸门，但 $\lambda_{\text{anchor}}=0$ | Episodic 涨点，Continual 易漂移 | 零掉点 |
| **4. `DQE-Online-TTA-KD`（本文）** | `DQE-v2` 硬闸门 + 前景 Z-Score KL + 锚定正则 | **后 60% 黑水段 `AP50` 显著抬升** | **跳过更新 100%，严格 0.00 掉点** |
| **5. `Oracle-Clear-DABLOG`**（上界） | 后 60% 仍给清水相机跑 `DA-BLOG` | 理论天花板 | — |

---

## 五、最小代码改动清单（零重训，单脚本闭环）

1. **新建 `tools/analysis/eval_uxo_wave6_online_tta.py`**（约 260 行）：
   - 复用 `da_cmold_phase27.py` 与 `run_uxo_sonar_regime_shift.py` 加载 `Val1531` 19 条录音并按样本 ID 帧号升序切 40% / 60%；
   - 实现 `run_online_tta_episode(...)` 与 `run_online_tta_continual(...)`，支持 `--base-type sonaraug|b0`、`--adapt-level d0|ood_marine_snow|ood_d5_veil`、`--gate-thr 0.35`、`--anchor-lambda 0.1`、`--lr 1e-3`；
   - **内置 4 项运行时硬断言**：
     1. 适应期输入字典严禁包含任何 GT 字段；
     2. 每次适应前后校验声呐回归头、前景头、Backbone、Neck 与教师快照权重最大差值严格 `== 0.0`；
     3. 记录每条录音与全局的**触发更新帧数 / 跳过帧数 / 平均 $g_{\text{eff}}$**；
     4. 汇总输出全体 / 见过档 / 未见档 / `gray_fog` / `floor_ellipse` 的 `AP50`、`mAP@[.5:.95]` 与 3 种子均值 ± SD。
2. **输出目录**：`runs/uxo-sonar-regime-fusion-lite/wave6-online-tta/`。

---

## 六、Go / No-Go 判定标准与后续扩展路径

- **主端点**：`Val1531` 后 60% 全黑评测段（全体 & 未见档）pooled `AP50` 与 `mAP@[.5:.95]`（`seed 0–2` 均值）。
- **Go 门槛（确立为下一篇独立主打论文）**：
  1. **记忆有效性（场景 A，Episodic）**：`B0-SonarAug` 底座后 60% 全黑段相对 `Frozen-Base` 净增 **$\ge +3.0$ pp `AP50`** 且 **3/3 种子为正**；无增强 `B0` 底座净增 **$\ge +6.0$ pp**；
  2. **防毒害安全性（场景 B）**：`ood_marine_snow` 与 `ood_d5_veil` 下相对 `Frozen-Base` 掉点 **$\le 0.05$ pp**（理想为 `0.00` pp，0 次毒帧更新），且显著优于 `Ungated-TTA`；
  3. **连续流稳定性（Continual）**：19 条录音不重置连续流下，见过档遗忘掉点 **$\le 1.0$ pp**，全体后 60% 黑水段仍保持正向净增。
- **Go 之后续路线**：扩至全部 8 种子（`seed 0–7`）→ 迁移到 `RGBS50` 长时序视频流做双数据集验证 → 冻结后在 `Test1449` 上做唯一一次盲测 → 成文投稿。
- **No-Go / 弱正诊断**：若仅更新末端分类头净增 $< +1.0$ pp，停在探路阶段做单变量诊断（仅放开 `multi_level_cls_convs` BN 仿射参数），不碰 `Test1449`。

---

## 七、可直接复制的 Agent 执行提示词

```text
请严格按预登记方案 `experiment/plans/2026_12_18/step2_wave6_dablog_online_tta_kd.md` 执行 **Wave 6（`DA-BLOG` 驱动的退化门控测试时在线自蒸馏 `Online TTA-KD`，零标注探路）**。

请先阅读：`AGENTS.md`、`handoff.md`、`experiment/plans/2026_12_18/step2_wave6_dablog_online_tta_kd.md`，以及参考实现 `tools/baselines/da_cmold_phase27.py`、`tools/baselines/run_uxo_wave2_sonaraug_lite.py` 和 `tools/baselines/run_uxo_sonar_regime_shift.py`。

执行要求与硬红线：
1. 原研究目录只读；全程仅使用 `Val1531`（19 条录音）与既有已完训权重，**严禁读取 `Test1449`**，**严禁重新训练底座**；适应阶段绝对禁止接触任何 GT 标签。
2. 新建 `tools/analysis/eval_uxo_wave6_online_tta.py`，按 `val.txt` 样本 ID 帧号严格升序将每条录音切分为前 40% 适应段 → 后 60% 全黑 (`dinf`, `v_cam=0`) 评测段。
3. 严格落实 4 项运行时断言：适应期无 GT 输入；更新前后 Backbone/Neck/回归头/前景头及初始教师快照权重差严格为 `0.0`；记录触发/跳过更新帧数与 $g_{\text{eff}}$ 统计；按全体/见过档/未见档/`gray_fog`/`floor_ellipse` 汇总 pooled COCOeval `AP50` 与 `mAP@[.5:.95]`。
4. 在本机 GPU（或空闲 5090）上对 `B0-SonarAug`（`runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/b0-sonaraug-seed{0..2}`）与无增强 `B0`（`runs/uxo-sonar-regime-fusion-lite/8seed-b8/b0-seed{0..2}`）完整跑完 5 组对照（`Frozen-Base`、`Ungated-TTA`、`NoAnchor-TTA`、`DQE-Online-TTA-KD`、`Oracle-Clear-DABLOG`），覆盖 Episodic（场景 A 清水→黑水 + 场景 B 海洋雪/极浑→黑水）与 Continual（正序 + 3 个随机录音序）。
5. 全部结果落盘至 `runs/uxo-sonar-regime-fusion-lite/wave6-online-tta/`，按方案第六节给出清晰的 Go / No-Go 判定（先用白话汇报核心数字），并同步更新 `experiment/results.md` 与 `handoff.md`。
```
