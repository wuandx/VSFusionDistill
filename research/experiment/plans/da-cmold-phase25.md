# DA-CMOLD 阶段 2.5 精准修正预登记协议（`da-cmold-phase25`）

- **立项日期**：2026-12-09
- **承接依据**：[阶段 2 预登记](da-cmold-phase2.md) · [阶段 2 实测与根因报告](../../runs/da-cmold-phase2/README.md)
- **输出根目录**：`runs/da-cmold-phase25/`（保留 `runs/da-cmold-phase2/` 全部历史产物不覆盖）
- **数据与环境**：6:2:2 `Train2655 / Val885`，本机单卡 `RTX 5060 Ti`，`seed=0`，FP32，固定末轮 `actual raw`。**严禁读取或评价 `Test885`**；原研究目录严格只读。

---

## 1. 针对阶段 2 查出的 3 个根因的最小精准修正

阶段 2（seed 0）已验证升级版 Z-score 路径 A 纯声呐大胜（`B1-eq = 66.13% mAP / 97.66% AP50 / 78.87% AP75`，超 `B0 +2.60 mAP / +2.83 AP75`），同时也暴露出双流组跌回 `63.8%–64.7%` 以及 `DQE` 在海洋雪噪点下虚高的三处精准根因。且 `Val885` 诊断证实 `B1-eq` 的纯改类上界 `Oracle-Cls` 仅 `66.15%`（`+0.02` 空间，仅 11 帧错类），说明双流收益必须来自**不破坏 `B1-eq` 的有界特征调制（`BoundedGlobalFiLM`）**。

本阶段严格只做以下 **3 处单点修正**：

1. **修正 1（全冻结 `B1-eq` 声呐支路 + 有界残差 `BoundedGlobalFiLM`）**：
   - 阶段 2 用 `AdamW(1e-4)` 放开 `sonar.neck + sonar.bbox_head`（4.73M 参数）微调 20 轮，洗掉了 `B1-eq` 的 SGD 定位泛化（`dinf` 跌 `-1.68` 至 `-7.39` 点）。
   - **修正**：将 `B1-eq` 的 `backbone + neck + bbox_head` **全部冻结并锁定在 `eval()` 模式**（可训参数从 4.98M 降至仅 **~252K**：`DQE-v2 + BoundedGlobalFiLM + TADF-ClsOnly`）。梯度经冻结的 `bbox_head` 畅通回传至 `BoundedGlobalFiLM` 与 `DQE-v2`；同时将 `Global-FiLM` 升级为有界平滑残差：
     $$\tilde{F}_s = F_s \odot \big(1 + 0.25\, g_{\text{eff}}\tanh(\Delta\gamma)\big) + 0.25\, g_{\text{eff}}\tanh(\Delta\beta)$$
     辅以轻量残差 L2 正则（`0.01 * mean(dgamma^2 + dbeta^2)`）与保守学习率（`AdamW lr=3e-4, wd=1e-3`）。**数学上保证所有双流模型在 `dinf` 端点精确等于 `B1-eq`（`66.13% / 78.87%`，误差 `0.000000`）**，从 Epoch 0 严格站在 `66.13%` 之上优化。
2. **修正 2（先验过关的强教师 `T-Clear-v25` + 一致化路径 A 均衡目标）**：
   - 阶段 2 中 `T-Clear` 自身跌至 `63.26%`，拿弱教师做路径 B 反而反向拉低 `M-Full d0` 至 `63.12%`。
   - **修正**：`T-Clear-v25` 在全冻结 `B1-eq` + 全冻结 `Bcam-M(25M)` 上仅训 `BoundedGlobalFiLM(192→128) + TADF-ClsOnly`，并保留与 `B1-eq` 一致的 **`L_det + L_PathA(Bcam-M, alpha_obj=0.5, beta_cls=0.25, tau_z=2.0)`** 训练目标，确保不偏离 `B1-eq` 最优点。**强教师硬闸门**：`T-Clear-v25` 在 `Val885 d0` 必须达到 `>= 66.13%`（不劣于 `B1-eq`）才放行 `M-Full-v25` 的路径 B。
3. **修正 3（置信耦合 + 通用噪点负样本的 `DQE-v2`）**：
   - 阶段 2 的 `ood_marine_snow`（`Bcam-deg` 仅 1 帧过线）与 `ood_mud_occlude`（0 帧过线）暴露出依赖拉普拉斯/梯度的 `DQE` 在高频噪点下未与相机检测置信度联动。
   - **修正**：
     - ① **结构级置信安全因子**：将视觉质量门控 $g_{\text{vis}}$ 与相机检测头最大目标概率 `max_obj` 构成平滑硬门限耦合：
       $$g_{\text{conf}} = \text{clamp}\!\left(\frac{\text{max\_obj} - 0.05}{0.25 - 0.05},\; 0,\; 1\right), \quad g_{\text{eff}} = g_{\text{vis}} \cdot g_{\text{conf}} \cdot \mathbb{I}[\text{camera\_valid} \land \max(I_c) > 10^{-6}]$$
       在正常 `d0–d4 / cast`（`max_obj ≈ 0.90 >> 0.25`）下 $g_{\text{conf}} \equiv 1$ 零影响；在相机彻底瞎掉（`max_obj <= 0.05`）时无论图像高频噪点多强，$g_{\text{eff}}$ 数学归零；而在重浑浊误报（如 `ood_d5_veil`，525 帧高分错类）时由 $g_{\text{vis}} \to 0$ 截断毒害。
     - ② **训练期通用失效负样本（8% 采样率，不窥探 OOD 评测参数）**：训练期以 8% 概率注入通用随机高斯噪声（`std ∈ [25, 60]`）或随机重散焦模糊（`sigma ∈ [6, 12]`），监督 $g_{\text{vis}} \to 0$，使视觉分支自身也学会拒绝高频噪点。

---

## 2. 实验臂矩阵（全部复用冻结 `B1-eq`、`Bcam-deg`、`Bcam-M`，同卡 RTX 5060 Ti，seed 0）

| 臂名 | 输出目录（`runs/da-cmold-phase25/seed-0/`） | 可训参数 | 训练损失与教师设置 | 回答的科学问题 |
|---|---|---|---|---|
| **`B1* (b1-eq)`** | （直接复用阶段 2 `66.13%`） | — | 纯声呐升级版 CMOLD 基准 | 单模态强基准与数学 `dinf` 下界 |
| **`T-Clear-v25`** | `t-clear-v25/` | 246K（`BoundedFiLM(192→128) + TADF-ClsOnly`） | 永远看 `d0`（`Bcam-M` 25M），`L_det + L_PathA(Bcam-M) + L_film_reg`，20 轮 | 冻结 `B1-eq` 下大容量清晰融合教师能否稳定超过 `66.13%`？ |
| **`F-Learn-v25`**（兼 `T-SameCap-v25`） | `f-learn-v25/` | 252K（`DQE-v2 + BoundedFiLM(128→128) + TADF-ClsOnly`） | `d0–d4, dinf, cast, noise_fail`，`L_det + 0.5 L_dqe + L_film_reg`（无路径 A/B），20 轮 | 修正 1+3 后无蒸馏动态融合能否守住 `dinf=66.13%` 并在 `d0–d3` 超过 `B1-eq`？ |
| **`M-Cap-v25`** | `m-cap-v25/` | 同 `F-Learn-v25` | + **路径 B**（冻结 `T-SameCap-v25` 看**相同浑浊度**，仅在有效相机帧上对齐 `mod_son_feats` + Z-score 分类），20 轮 | 2×2 归因：纯同浊度蒸馏正则收益（`M-Cap-v25 − F-Learn-v25`） |
| **`M-Priv-v25`** | `m-priv-v25/` | 同 `F-Learn-v25` | 相对 `M-Cap-v25` **唯一改动**：同一冻结 `T-SameCap-v25` 永远看 **`d0` 清水图**，20 轮 | 2×2 归因：纯清水特权净收益（`M-Priv-v25 − M-Cap-v25`） |
| **`M-Full-v25`**（DA-CMOLD v2.5） | `m-full-v25/` | 同 `F-Learn-v25` | + **路径 A**（融合头 `Bcam-M(d0)` 均衡 Z-score CMOLD）+ **路径 B**（`T-Clear-v25(d0)` 特征与校准响应蒸馏）+ `0.5 L_dqe` + `L_film_reg`，20 轮 | 完整 DA-CMOLD v2.5 能否全谱 `d0–dinf` 守底并反超 `B1-eq` 与 `F-Rule-B1`？ |
| **`eval-stress-v25`** | `stress-test/` | 零训练 | 在完全相同的 3 档域外压力（`ood_d5_veil / ood_marine_snow / ood_mud_occlude`）上对比 `F-Rule-B1` vs 4 组 Phase 2.5 模型 | 检验 `DQE-v2` 是否同时彻底解决 `ood_d5_veil` 误报毒害与 `ood_marine_snow / ood_mud_occlude` 噪点欺骗 |

---

## 3. 强制前置自检（`selftest`）与定量闸门

1. **前置自检 5 项断言**（输出 `runs/da-cmold-phase25/selftest.json`）：
   - ① `dinf` 与 `camera_valid=False` 输出误差 **`0.0`（`< 1e-6`）**；
   - ② `TADF-ClsOnly` 有效相机下改类非零且空间 `objectness` 改动 **`0.0`**；
   - ③ **`DQE-v2` 置信安全断言**：在非零高噪点图像且相机 `max_obj <= 0.05` 时，`g_eff` 精确为 **`0.0`**，输出误差 **`0.0`**；
   - ④ 路径 A + 路径 B + `L_det` + `L_dqe` + `L_film_reg` 均有限非零，`DQE-v2 / BoundedGlobalFiLM / TADF-ClsOnly` 全部梯度有限非零；
   - ⑤ 执行真实 `opt.step()` 后，**`B1-eq` 声呐全网（`backbone + neck + bbox_head`）、`Bcam-deg`、`Bcam-M`、`T-Clear-v25` 全部参数变动严格为 `0.0`**。
2. **强教师闸门**：`T-Clear-v25` 在 `Val885 d0` 必须满足 `mAP >= 66.13%`（不劣于 `B1-eq`）；若低于 `66.13%` 立即记录并诊断，不用弱教师做路径 B。
3. **主验收与多种子触发条件**：
   - `dinf` 端点数学等于 `66.13% / 78.87%`（零掉点）；
   - `DQE-v2` 标准 7 档严格单调且 `|cast − d0| < 0.10`；
   - 3 档 OOD 压力测试上 `M-Full-v25` 全部守住 `~66.13%`（零毒害，在 `ood_d5_veil` 击败 `Rule-Fixed`、`Rule-DCP`，在 `ood_marine_snow` 门控正确归零不虚高）；
   - 最终对比 `M-Full-v25` 与 `B1-eq / F-Rule-B1 / F-Learn-v25 / M-Cap-v25 / M-Priv-v25` 实测全谱均值与 `AP75`，按真实读数决定是否将核心臂扩至 `seed 1, 2`。

---

## 4. 闸门触发与结构剪枝登记（2026-12-09 实证驱动，不覆盖旧产物）

1. **实测触发强教师闸门**：
   - 首轮 `T-Clear-v25`（含 `TADF-ClsOnly`）在 `Val885 d0` 仅得 `64.61%`（`dinf` 精确锁死 `66.13%`），`F-Learn-v25` 在 `d0` 仅得 `64.19%`（`dinf 66.13%`），未通过 `>= 66.13%` 强教师闸门，按规矩立即停止未启动下游学生；
   - 同批 `F-Learn-v25` 在 3 档 OOD 压力测试上已验证 **`DQE-v2` 全面大胜**：`ood_d5_veil = 66.15% (g=0.0030)`、`ood_marine_snow = 66.13% (g=0.0000)`、`ood_mud_occlude = 66.13% (g=0.0000)`，三档零毒害且全部优于 `Rule-Fixed / Rule-DCP`。
2. **零训练反事实定位出唯一元凶（`TADF` 破坏 YOLOX 跨格置信排序）**：
   - 在已完训的同一份权重上拆开 `BoundedGlobalFiLM` 与 `TADF-ClsOnly`（零重新训练，`Val885 d0`）：
     - `T-Clear-v25`：**仅保留 `BoundedGlobalFiLM`（去掉 `TADF`）飙升至 `66.82% mAP / 97.64% AP50 / 79.54% AP75 / 71.90% AR100`**（超 `B1-eq +0.69 mAP / +0.67 AP75`，超 `B0 +3.29 mAP`！）；而单独 `TADF` 暴跌至 `63.75% / 74.60%`；
     - `F-Learn-v25`：**仅保留 `BoundedGlobalFiLM`（去掉 `TADF`）飙升至 `66.80% mAP / 97.66% AP50 / 79.17% AP75 / 71.89% AR100`**（超 `B1-eq +0.67 mAP / +0.30 AP75`！）；而单独 `TADF` 暴跌至 `63.35% / 73.80%`。
   - **机理**：YOLOX 检测打分为 $\sigma(\text{obj})\times\sigma(\text{cls})$，而 `TADF` 仅在每图少数 SimOTA 正样本上受 BCE 监督、对其余 8,395 格无约束（实测对负类给出 `dc_min = -12.77` 极端偏移），直接破坏了邻格与跨图的校准打分排序；反观 `BoundedGlobalFiLM` 经冻结 `B1-eq` 检测头自然输出良好校准的分类与框回归微调，同时提升语义与高 IoU 定位。
3. **正式剪枝方案（保留旧 `t-clear-v25/` 与 `f-learn-v25/` 存档，新增 `-film` 无 TADF 完整 5 臂矩阵）**：
   - 正式剪除模块 3（`TADF`）及对应训练期 `son_cls_drop`，定型极简物理诚实架构：**全冻结 `B1-eq` + `DQE-v2` + `BoundedGlobalFiLM`**（约 24.6 万可训参数）；
   - 新目录：`t-clear-film/`、`f-learn-film/`（兼 `T-SameCap-FiLM`）、`m-cap-film/`、`m-priv-film/`、`m-full-film/`、`stress-test-film/`；先通过更新版 `selftest-film`，再完整跑完 5 臂与 3 档 OOD 压力测试。

---

## 5. 核心 4 臂多种子复核预登记（`seed ∈ {0, 1, 2}`，2026-12-09 批准选项 A）

1. **目的**：检验阶段 2.5 关键结论在跨随机种子下的统计稳定性（`Val885` `mean ± std`，样本标准差 `ddof=1`），包括：① `B1-eq − B0` 的去饱和 Z-score CMOLD 纯声呐底盘飞跃；② `M-Full-FiLM − B1-eq` 在全谱均值、`d0 mAP`、`d0 AP75` 的稳定增量；③ `M-Full-FiLM − F-Learn-FiLM` 的大容量清晰教师 + 路径 A 均衡净增益；④ `DQE-v2` 在 7 档标准退化单调性与 3 档 OOD 压力测试零毒害上的可重复性。**全程仍不读取、不评价 `Test885`**。
2. **唯一改动与严格同源控制**：
   - **固定共享的相机前端与清晰教师**（3 个种子完全复用同一冻结权重，避免引入额外无关方差）：`Bcam-M`（`4754fc17...`）、`Bcam-deg`（`8ed6f7c3...`）与初始权重 `COCO-S`（`4592a793...`）；
   - **唯一改动**：对每个新种子 `s ∈ {1, 2}` 独立运行完整声呐与融合流水线（所有超参、轮数、学习率、损失配比与 `seed 0` 完全一致，严禁跨种子混用权重）：
     1. **`B0`**（`runs/da-cmold-phase25/seed-{s}/b0-sonar/`）：纯声呐 50 轮 SGD（与阶段 1 `b0-sonar` 同源函数 `train_single_stream`）；
     2. **`B1-eq`**（`runs/da-cmold-phase2/seed-{s}/b1-eq/`）：路径 A 升级版 Z-score CMOLD（`alpha_obj=0.5, beta_cls=0.25, tau_z=2.0`），50 轮 SGD；
     3. **`F-Rule-B1`**（`runs/da-cmold-phase2/seed-{s}/stress-test/`）：零训练，基于该种子 `B1-eq` 跑完 7 档标准 + 3 档 OOD 规则对照；
     4. **`T-Clear-FiLM`**（`runs/da-cmold-phase25/seed-{s}/t-clear-film/`）：全冻结该种子 `B1-eq` + 冻结 `Bcam-M`，`--no-tadf`，20 轮（`d0`）；
     5. **`F-Learn-FiLM`**（`runs/da-cmold-phase25/seed-{s}/f-learn-film/`）：全冻结该种子 `B1-eq` + 冻结 `Bcam-deg`，`--no-tadf`，20 轮（无路径 A/B）；
     6. **`M-Full-FiLM`**（`runs/da-cmold-phase25/seed-{s}/m-full-film/`）：全冻结该种子 `B1-eq` + 冻结 `Bcam-deg` + 冻结该种子 `T-Clear-FiLM` + 冻结 `Bcam-M`，`--no-tadf`，20 轮（路径 A + 路径 B）；
     7. **`eval-stress --film-only --seed {s}`**（`runs/da-cmold-phase25/seed-{s}/stress-test-film/`）：零训练 3 档 OOD 压力测试。
   - **历史产物不覆盖**：`seed 0` 所有历史权重与 JSON 原样保留（`B0` 复用 `runs/da-cmold-phase1/b0-sonar/`，`B1-eq` 复用 `runs/da-cmold-phase2/seed-0/b1-eq/`，`-film` 复用 `runs/da-cmold-phase25/seed-0/`）。
3. **判定标准与停止条件**：
   - 每个种子均须通过：① 强教师闸门（`T-Clear-FiLM d0 >= B1-eq(s)`）；② `dinf` 精确等于该种子 `B1-eq`（误差 `0.00`）；③ `DQE-v2` 7 档严格单调且 `|cast − d0| < 0.10`；④ 3 档 OOD 门控压至 `< 0.05` 且无掉点；
   - 若任一种子出现 NaN 或强教师闸门明显失效（`< B1-eq(s) − 0.20`），立即停止并记录原因；全部完成后输出机器汇总 `runs/da-cmold-phase25/multiseed_summary.json` 并按真实读数更新总账与论文草稿。
