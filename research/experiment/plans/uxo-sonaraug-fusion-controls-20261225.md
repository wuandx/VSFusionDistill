# 预登记：强底座 `B0-SonarAug` 上 `DA-BLOG` 融合对照与消融核验（验证 3，2026-12-25）

> **状态**：已启动执行（仅零训练只读评测 `Val1531`，绝不读取 `Test1449`、`test_content_read = False`）。
> **定位**：服务论文主线重塑——以退化感知声光门控融合 **`DA-BLOG`** 为绝对主角，在强底座 `B0-SonarAug`（`Val1531` 8 种子 `76.22% AP50`）上补齐此前仅在弱底座 `B0`（`46.22%`）上跑过的 5 组手工规则 10 档对照、同权重 `Post-NMS` 消融、`β` 敏感性曲线与 8 种子 `Oracle-Cls` 固定框改类上限，确保论文主表、规则对比表与消融表底座完全对齐。

## 1. 实验名称与目的

- **实验名称**：`uxo-sonaraug-fusion-controls-val1531`（对应讨论中的**验证 3**）。
- **核心问题**：当声呐底座通过 `SonarAug` 抬升至高召回强基线（`76.22%`）后，
  1. 端到端 `DA-BLOG` 相对 5 组传统 NMS 后手工规则（`Rule-Fixed` / `Rule-Fixed-a060` / `Rule-Hard` / `Rule-IQM` / `Rule-DCP`）的清水增益优势与 OOD（极重白雾 / 海洋雪 / 暗泥遮挡）防毒害优势是否依然显著？
  2. 固定完全相同的已训练 `DQE-v2` 权重，仅将融合从 NMS 前对数几率门控移至 NMS 后置信度重加权（`Post-NMS`），在强底座上会损失多少 `AP50 / mAP`？
  3. 端到端 `DA-BLOG` 在全部 8 种子上的 $\beta$ 敏感性是否仍呈现宽稳平台，且是否稳健超过 NMS 后固定框改类上限 `Oracle-Cls`（证明 NMS 前“救框”机制在 8 种子上普遍成立）？

## 2. 唯一改动与固定不变项

- **零训练只读复用**：直接加载已冻结且 SHA-256 核验通过的 `runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/b0-sonaraug-seed{0..7}/raw_epoch_20.pth`（共 8 组）及对应 `val1531_dinf_predictions.json`，不修改任何权重、训练超参或数据划分。
- **唯一对比变量**：
  - 3.1 `Oracle-Cls`（8 种子）：沿用 `tools/analysis/oracle_uxo_sonar_regime.py` 同公式，仅将 `IoU ≥ 0.50` 异类预测改标为真值类，统计整体与逐声呐外观档（`seen / unseen / gray_fog / floor_ellipse / fence_stripe / multipath_stripe / heavy_stripe`）。
  - 3.2 `5 组手工规则 10 档`（8 种子）：完全沿用 `tools/analysis/diag_uxo_regime_fusion_beta_rules.py` 的 `compute_iqm` 与 `apply_rule_rescoring`（`Rule-Fixed α=0.25`、`Rule-Fixed-a060 α=0.60`、`Rule-Hard`、`Rule-IQM`、`Rule-DCP`），输入同一冻结 `Bcam-deg-regime`（自 `raw_epoch_20.pth` 的 `model.camera` 导出）在 `Val1531` 10 档上的 Top-1 检测结果。
  - 3.3 `Post-NMS` 消融（8 种子 × 10 档）：完全沿用 `tools/baselines/run_uxo_wave1_postnms.py`（主口径 `α=0.25`，另附 `α=0.60` 敏感性对照），保持相同 `DQE-v2` 有效门值 `g_eff * has_fg` 与光学类别后验 `p_cam`，仅将融合位置从 NMS 前移至 NMS 后。
  - 3.4 `β` 敏感性扫描（8 种子，`Val1531 d0`）：冻结 `DQE-v2` 与双流特征，扫描 $\beta \in \{0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0\}$ 及 `learned_beta`。

## 3. 前置一致性闸门（必须全部通过，否则停止）

1. **零测试集接触**：全脚本仅加载 `Val1531`（精确 `1,531` 帧），断言 `test_content_read == False`。
2. **相机分支逐位一致**：核验 `wave2-sonaraug-lite/b0-sonaraug-seed0` 与 `8seed-b8/b0-sonar-seed0` 中 `model.camera` 权重最大差为 `0.0`，且本机复算 `Bcam-deg-regime` 在 `Val1531` `d0 / d2 / cast / ood_d5_veil` 的 `AP50` 与历史登记（`92.69% / 93.96% / 93.32% / 7.03%`）误差 `< 0.05 pp`。
3. **历史手工规则口径对齐**：用本机生成的 `cam_top1` 与 `IQM` 在 `8seed-b8/b0-sonar-seed0` 的 `dinf` 预测上复算 `Rule-Fixed`（`d0`、`ood_d5_veil`），核验与历史 5090 产物 `diag-rules-val1531.json`（`50.9520% / 46.2457%`）误差 `< 0.05 pp`。
4. **种子 0–2 `Oracle-Cls` 与 `d0` 复算对齐**：核验 `seed 0–2` `Oracle-Cls` 均值与 `wave2/b0-sonaraug/oracle-cls-val1531.json`（`82.8240%`）一致，`β=0.0` 与 `dinf` 一致、`β=learned_beta` 与已存档 `val1531_d0_predictions.json` 误差 `< 0.05 pp`。

## 4. 判定标准与停止条件

- **配对统计口径**：全部 8 种子报告 `mean ± SD` 及自由度 `df = 7` 的配对 $t$ 95% 置信区间（$t_{0.975,7}=2.3646$）与正种子数 `/8`，同时单列 `seed 0–2` 均值以方便与历史旧 `B0`（`seed 0–2`）表对照。
- **关键检验指标**：
  - `DA-BLOG` 相对最强手工规则在 `d0` 上是否达到 `8/8` 正且 95% CI 不含零，同时在 `ood_d5_veil` 与 `ood_marine_snow` 保持 `g_eff < 0.01`、零掉点（对比手工规则在海洋雪下门值被骗至 `1.000`）；
  - `DA-BLOG`（NMS 前）相对同权重 `Post-NMS`（`α=0.25` 及 `α=0.60`）在 `d0` 上是否达到 `8/8` 正；
  - `DA-BLOG` 相对 8 种子 `Oracle-Cls` 在 `d0` 上差值与正种子数（客观记录是否稳定反超）。
- **停止条件**：本实验为一次性只读诊断，不据结果修改任何模型超参或触发 `Test1449` 重复记分；任一前置一致性闸门失败立即报错停止并排查原因。

## 5. 后续待用户确认的 `SonarAug` 边界验证草案（本轮未启动训练）

1. **验证 1（`SonarAug` 物理子项消融，`Train1445 / Val1531`，`seed 0–2`）**：`Only-Fog`、`Only-Stripe`、`Only-GammaSpeckle`、`Generic-Aug`（普通亮度/对比度/高斯噪声），逐外观档拆解“域匹配红利”与“通用声学泛化”。
2. **验证 2a（UXO 原版 6:2:2 非跨外观域划分 `Train2655 / Val885`，`seed 0–2`）**：`B0` vs `B0-SonarAug`。
3. **验证 2b（外部数据集 `RGBS50` 7 类 `Train19021 / Val6518`，单种子探路或 3 种子）**：`A0` vs `A0-SonarAug`。
