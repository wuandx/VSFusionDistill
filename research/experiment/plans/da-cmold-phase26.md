# DA-CMOLD 阶段 2.6 预登记协议（`da-cmold-phase26`：路径 A 预热稳健化 + 零背景泄露前景语义融合 `SGF` 与 3-seed 复核）

- **立项日期**：2026-12-09
- **立项依据**：[阶段 2.5 协议 §5](da-cmold-phase25.md) 在 `seed 1` 触发强教师停机闸门（`T-Clear-FiLM d0 = 57.67% < B1-eq 58.43%`），暴露出两个真实根因，经用户批准按方案 1 精准修复后再完成 3-seed 复核。
- **输出根目录**：`runs/da-cmold-phase26/`（保留 `runs/da-cmold-phase2/` 与 `runs/da-cmold-phase25/` 全部历史产物不覆盖；`B1-warm` 存于 `runs/da-cmold-phase2/seed-{s}/b1-warm/`，不覆盖 `b1-eq/`）。
- **数据与环境**：6:2:2 `Train2655 / Val885`，单卡 `RTX 5060 Ti`，FP32，固定末轮 `actual raw`，`seed ∈ {0, 1, 2}`。**全程严禁读取或评价 `Test885`**；原研究目录严格只读。
- **共享冻结光学前端与初始化**：`Bcam-M`（`4754fc17...`）、`Bcam-deg`（`8ed6f7c3...`）、`COCO-S`（`4592a793...`）。

---

## 1. 针对 `seed 1` 暴露的两个真根因的精准修正

| 根因（`seed 1` 实证） | 阶段 2.6 唯一精准修正 | 数学/物理保证 |
|---|---|---|
| **根因 1（`B1-eq` 无预热跨 seed 高方差）**：`B0` 两 seed 极稳（`63.53% / 64.17%`），但 `B1-eq` 从第 1 轮随机检测头直接强拉 Top-9 排序蒸馏，导致 `seed 1` 早期卡入坏盆地（`58.43% / AP75 62.49%`，`-5.73` 点）。 | **`B1-warm`（定位优先线性 KD 预热）**：在 `da_cmold_phase2.py train-b1` 固定 `alpha_obj=0.5, beta_cls=0.25, tau_z=2.0` 不变，仅增加 `--kd-warmup-start 15 --kd-warmup-end 25`（Ep 1–15 纯检测预热 `kd_scale=0`，Ep 16–25 线性升至 `1.0`，Ep 26–50 满权重）。 | 前 15 轮严格沿稳健 `B0` 轨迹先把声呐目标定位与 objectness 峰位学准，再引入清晰相机教师排序与 Z-score 软分类。 |
| **根因 2（`BoundedGlobalFiLM` 池化 95% 背景纹理且未传入相机前景类别）**：`Val885` 录音 `101416` 上 `Bcam-deg d0` 错类为 `0/81`，但 `BoundedGlobalFiLM`（输入整图 `GAP/GMP(cam_feats)`）反而把 `B1-s1` 错类从 `13/81` 推恶化至 `23/81`，导致 `d0 < dinf` 曲线倒挂。 | **零背景泄露前景语义门控融合 `SGF`（`DQE-v2 + SemanticFiLM + ConvexClsGate`）**：<br>① 保留 2/2 种子全过的 **`DQE-v2`**（7 档单调 + 3 档 OOD 零毒害）；<br>② **`SemanticFiLM`** 条件输入改为纯 7 维前景语义置信向量 `[cam_evid (3D), cam_conf (4D)]`（**零背景像素特征！**`scale=0.15`, `L2 reg=0.02`, 仅 ~25K 参数）；<br>③ **`ConvexClsGate`** 以单标量有界权重 $\lambda = 0.40\,\sigma(\theta_\alpha)\,g_{\text{eff}}\,\mathbb{I}[\text{max\_obj}>0.05]$ 在概率空间对声呐类别做保序凸组合：$p_{\text{fused}} = (1-\lambda)p_s + \lambda p_{\text{cam}}$，不动 `son_obj`，无自由逐格 `Conv2d` 参数。 | ① 特征调制对未见录音水箱背景纹理**100% 不变**；<br>② 概率空间凸组合有界校准、绝不发生 `TADF` 的 `-12.77` 负格漂移；<br>③ 相机清晰准确时必然把错类拉向正类，绝不把 `0/81` 录音反向推错；<br>④ $g_{\text{eff}}=0$ 时精确旁路（`diff == 0.0`）。 |

---

## 2. 执行顺序与快速证伪闸门（避免无效算力）

1. **前置自检 `selftest`**（`runs/da-cmold-phase26/selftest.json`，5 项全过才启动融合训练）：
   - ① `dinf` 与 `camera_valid=False` 严格零毒害（`diff == 0.0`）；
   - ② `DQE-v2` 高拉普拉斯噪点图安全断言（`cam_max_obj <= 0.05 -> g_eff == 0.0, diff == 0.0`）；
   - ③ **零背景泄露 & 凸校准保序断言**：大幅扰动 `cam_feats`（模拟换背景）而固定 `[cam_evid, cam_conf, gate]` 时，`SemanticFiLM` 与 `ConvexClsGate` 输出变化严格为 `0.0`；`ConvexClsGate` 激活时 `cls` 有效变动且 `obj` 变动严格为 `0.0`；
   - ④ 真实 6:2:2 批次 `L_det / L_dqe / L_PathA / L_PathB` 全部有限非零，`DQE-v2 / SemanticFiLM / ConvexClsGate` 梯度有限非零；
   - ⑤ 真实 `opt.step()` 后，冻结的 `B1-warm` 全网（`backbone + neck + bbox_head`）、`Bcam-deg`、`Bcam-M`、`T-Clear-SGF` 全部参数变动严格为 `0.0`。
2. **快速证伪闸门 1（先验 `B1-warm` 于 `seed 1`）**：
   - 先在刚刚塌陷的 **`seed 1`** 上单跑 `B1-warm`（50 轮）。**判定标准**：必须彻底救回 `seed 1` 塌陷（相对 `B1-eq-s1 58.43%` 显著跃升，且至少不劣于 `B0-s1 64.17% − 0.5%`，理想超越 `B0-s1`）。
   - 若 `seed 1` 过门，立即补跑 `B1-warm (seed 0)`、`B0 (seed 2)`、`B1-warm (seed 2)`，形成完整的 3-seed 纯声呐底盘对比；若 `seed 1` 仍塌陷，立即停止并重审路径 A 损失设计。
3. **3-seed 融合矩阵（`seed ∈ {0, 1, 2}`，仅在闸门 1 通过后执行）**：
   - 每个种子 `s ∈ {0, 1, 2}` 严格以同种子 `B1-warm(s)` 为冻结声呐底盘，跑齐：
     - `F-Rule-B1warm`（零训练，10 档标准 + OOD 规则对照）
     - `T-Clear-SGF`（25M 清晰融合教师，20 轮 `d0`，强教师闸门：`d0 >= B1-warm(s)`）
     - `F-Learn-SGF`（`DQE-v2 + SemanticFiLM + ConvexClsGate`，无路径 A/B，20 轮）
     - `M-Full-SGF`（完整 DA-CMOLD v2.6：`DQE-v2 + SemanticFiLM + ConvexClsGate` + 路径 A + 路径 B，20 轮）
     - `eval-stress`（3 档零训练 OOD 压力测试）
4. **最终 3-seed 汇总与停机规则**：
   - 生成 `runs/da-cmold-phase26/multiseed_summary.json`（3-seed `mean ± std`，`ddof=1` 样本标准差 + 逐种子配对差值）；
   - 验收标尺：3 个种子均满足 `dinf == B1-warm(s)`、`DQE-v2` 7 档严格单调且 `|cast − d0| < 0.10`、3 档 OOD 零毒害、`M-Full-SGF` 3-seed 均值全面领先 `B0`、`B1-warm` 与 `F-Rule-B1warm` 且跨录音绝不倒挂。
