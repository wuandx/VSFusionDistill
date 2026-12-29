# DA-CMOLD 阶段 2.7 预登记协议（`da-cmold-phase27`：`DA-CMOLD-Lite`——全冻结稳健 `B0` + `DQE-v2` + `BayesianLogOddsGate`，完整 3-seed 实测）

- **立项日期**：2026-12-10
- **立项依据**：阶段 2.6 完整 3-seed（`seed 0/1/2`）证实：① 纯声呐 `B0` 是 3 种子最稳、均值最高的声呐底盘（`64.02 ± 0.44%`，高于 `B1-warm 63.57 ± 1.55%`）；② `DQE-v2` 门控在 3/3 种子上 100% 稳定通过 7 档单调、偏色不变与 3 档 OOD 零毒害；③ 阶段 2.7 前置零训练探针进一步查明：概率空间加法凸组合 `ConvexClsGate` 会在相机少数错类帧（`17/885`）上向零概率类别注入质量、催生额外误报框拉低 `AP75`；而**对数几率空间的贝叶斯一致门控 `BayesianLogOddsGate`**（$\tilde{c}_s(c) = c_s(c) + \beta\, g_{\text{eff}}\,\mathbb{I}[\text{max\_obj}>0.05]\,(2p_{\text{cam}}(c)-1)$）既不饱和截断、也不在背景/非预测类别催生误报框，且完全不动 `bbox` 与 `objectness`。经用户批准按**分支 A**，正式定型 **`DA-CMOLD-Lite`（全冻结 `B0` + `DQE-v2` + `BayesianLogOddsGate`，仅 53.2K 可训参数）** 并完成完整 3-seed 实测。
- **输出根目录**：`runs/da-cmold-phase27/`（保留 `phase2 / phase25 / phase26` 全部历史产物不覆盖）。
- **数据与环境**：6:2:2 `Train2655 / Val885`，单卡 `RTX 5060 Ti`，FP32，固定末轮 `actual raw`，`seed ∈ {0, 1, 2}`（样本标准差 `ddof=1`）。**全程严禁读取或评价 `Test885`**；原研究目录严格只读。

---

## 1. 相对阶段 2.6 的唯一改动（两处极简化精炼）

1. **声呐冻结底盘切换为 3-seed 最稳 `B0`**：逐种子复用已完训 `B0(s)`（`seed 0: 2c4fb40c… 63.53%`、`seed 1: 3960b839… 64.17%`、`seed 2: 2d3af8d9… 64.37%`，3 种子均值 `64.02 ± 0.44%`），全程冻结（`backbone + neck + bbox_head` 全部锁定 `eval()` + `no_grad()`）。
2. **剪除 `SemanticFiLM` 与无效路径 B，并将 `ConvexClsGate` 升级为 `BayesianLogOddsGate`**：
   $$\tilde{c}_s(c) = c_s(c) + \beta \cdot g_{\text{eff}} \cdot \mathbb{I}[\text{cam\_max\_obj} > 0.05] \cdot \big(2\, p_{\text{cam}}(c) - 1\big), \quad \beta = 0.2 + 1.3\,\sigma(\theta_\beta) \in (0.2, 1.5)$$
   总计仅 **53,218** 可训参数（无特征调制、零框回归扰动 `diff == 0.0`、零 `objectness` 排序扰动 `diff == 0.0`、$g_{\text{eff}}=0$ 精确旁路 `diff == 0.0`）。训练日程保持 20 轮、AdamW `lr=3e-4, wd=1e-3`、batch 8、`loss_cls + 0.5 loss_dqe`（含 8% 通用高斯噪声/散焦模糊失效负样本监督 `g_vis → 0`）。

---

## 2. 完整 3-seed 对照矩阵（`seed ∈ {0, 1, 2}`，全部严格同底盘 `B0(s)`）

| 臂名 | 输出目录（`runs/da-cmold-phase27/seed-{s}/`） | 说明 | 回答的科学问题 |
|---|---|---|---|
| **`B0`** | （直接复用 3 种子冻结权重） | 纯声呐单流无蒸馏基线（`64.02 ± 0.44%`） | 单模态稳健底盘与数学 `dinf` 下界 |
| **`F-Rule-B0`** | `f-rule-b0/` | 零训练，在同种子 `B0(s)` 上跑齐 `Rule-Fixed (α=0.25/0.60)`、`Rule-Hard`、`Rule-IQM`、`Rule-DCP` 的 7 档标准 + 3 档 OOD | 100% 同底盘非深度学习手工规则公平对照 |
| **`DA-CMOLD-Lite`**（`b0-gatecls`） | `b0-gatecls/` | 全冻结 `B0(s)` + 冻结 `Bcam-deg` + `DQE-v2` + `BayesianLogOddsGate`（53.2K 参数，20 轮） | 极简零框扰动贝叶斯对数几率融合能否在 3 种子上同时守住最高 `B0` 底盘、稳定抬升 `d0–d3` mAP/AP50/AP75 且全胜 3 档 OOD？ |
| **`eval-stress`** | `stress-test/` | 零训练 3 档域外极端失效测试（`ood_d5_veil / ood_marine_snow / ood_mud_occlude`） | 3-seed 验证动态门控防毒害与抗海洋雪噪点欺骗的可重复性 |

---

## 3. 前置自检与定量验收标准

1. **前置自检 5 项硬门**（`runs/da-cmold-phase27/selftest.json`）：
   - ① `dinf` 与 `camera_valid=False` 误差严格为 **`0.0`**；
   - ② `DQE-v2` 高拉普拉斯纯噪点图安全门（`cam_max_obj <= 0.05 -> g_eff = 0.0, diff = 0.0`）；
   - ③ **零回归 & 零排序扰动硬断言**：`g_eff > 0` 激活时 `cls` 有效变动（`> 1e-4`），而 **`bbox` 变动严格 `0.0`、`obj` 变动严格 `0.0`**；
   - ④ 真实 6:2:2 批次 `loss_det / loss_dqe` 有限非零，`dqe_v2` 与 `convex_cls_gate` 梯度有限非零；
   - ⑤ 执行真实 `opt.step()` 后，冻结 `B0` 全网与冻结 `Bcam-deg` 参数变动严格为 **`0.0`**。
2. **3-seed 验收标准**：
   - 3/3 种子 `dinf` 精确等于 `B0(s)`（误差 `0.00`）；
   - 3/3 种子 `DQE-v2` 7 档严格单调且 `|cast − d0| < 0.05`；
   - 3/3 种子 3 档 OOD 零毒害（`g < 0.02`），在 `ood_d5_veil` 上 3/3 显著止损击败 `Rule-Fixed`、`Rule-DCP`，在 `ood_marine_snow` 3/3 免疫高频噪点；
   - 3-seed `mean ± std` 全谱均值与 `d0` 稳定高于 `B0 (64.02 ± 0.44%)` 与历史 `B1-warm / M-Full-SGF (63.57 / 63.71%)`，且不出现 `seed 2` 的 `AP75` 回归掉点。

---

## 4. 实测后更正与验收结果（2026-12-10 追加，不改写上文预登记原文）

- **参数口径更正**：上文 §1 写「总计仅 `53,218` 可训参数」，实测为 **`52,898`**（`runs/da-cmold-phase27/selftest.json` 与各 `seed-{s}/b0-gatecls/status.json`），以实测为准。
- **验收结果**：§3.1 五项前置自检 5/5 PASS；§3.2 第 1–3 条全部达成；第 4 条**部分达成**——均值与 `d0` 高于 `B0 / B1-warm / M-Full-SGF` 成立，但「不出现 `seed 2` 的 `AP75` 回归掉点」未达成（`seed 2` `d0 AP75 −0.16` 点、`d0 mAP −0.07` 点）。完整读数与边界见 [runs/da-cmold-phase27/README.md](../../runs/da-cmold-phase27/README.md) 与 [experiment/results.md](../results-2026-12-29.md)。
