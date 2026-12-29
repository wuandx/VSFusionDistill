# 预登记：Wave 2 `B0-SonarAug` 底座 + `DA-CMOLD-Lite` 在线门控融合（`seed 0–2`）

> **协议约束**：遵守 `AGENTS.md` 硬规矩。原研究目录只读；全程仅在 `Train1445 / Val1531` 上训练与评测，**`Test1449` 封存不读（`test_content_read = False`）**。

## 1. 目的

`Wave 2 (B0-SonarAug)` 已在 `Val1531` 上将纯声呐 3 种子均值 `AP50` 从 `51.64%` 提至 `75.95%`（`gray_fog` 定位召回 `LocR50@0.25` 从 `46.55%` 提至 `88.18%`），且离线统计显示 `B0-SonarAug` 在 `gray_fog` 上仍有 `+19.19 pp` 的 `Oracle-Cls AP50` 改类空间（`58.19% → 77.38%`）。本实验检验将 `DA-CMOLD-Lite`（`DQE-v2` + NMS 前 `BayesianLogOddsGate`，严格 $\Delta\text{Box}\equiv 0, \Delta\text{Obj}\equiv 0$）外挂到冻结 `B0-SonarAug` 底座上后，能否把“声呐增强救漏检”与“光学门控救错类”稳定叠加，同时守住黑屏与三档 OOD 零掉点。

## 2. 唯一改动

相对 `8seed-b8` 的 `B0 + DA-CMOLD-Lite`（`seed 0–2`）：
- **唯一改动**：冻结声呐底座由阶段 2 `B0` 替换为同种子 `Wave 2 B0-SonarAug`（`wave2/b0-sonaraug/seed{0,1,2}/raw_epoch_9050steps.pth`）。
- **完全保持不变**：冻结退化增强光学支路 `Bcam-deg-regime`（`bcam-deg-regime/raw_epoch_9050steps.pth`）、`DA-CMOLD-Lite` 结构与超参（$\beta \in (1.0, 12.0), \beta_{\text{init}}=8.0$，`son_cls_drop=0.25`，`batch_size=8`，`epochs=20`，`lr=3e-4`）、`Train1445 / Val1531` 划分与 10 档（`d0–d4, dinf, cast, ood_d5_veil, ood_marine_snow, ood_mud_occlude`）评测协议。

## 3. 对照

1. **同种子纯声呐底座（`dinf`）**：`B0-SonarAug`（`Val1531` 3 种子均值 `75.95%` AP50 / `44.91%` mAP），衡量在线相机门控净增 `d0 − dinf`；
2. **同种子原底座融合**：`8seed-b8` 的 `B0 + DA-CMOLD-Lite`（`seed 0–2` `d0` 均值 `68.15%` AP50 / `38.91%` mAP），衡量“强底座 + 在线门控”相对“原底座 + 在线门控”的叠加净收益。

## 4. 判定标准与停止条件

- **前置闸门**：必须先通过 `DA-CMOLD-Lite` 5 项 CUDA 数学断言自检（`selftest.json` `passed == true`，`dinf` 与 `v_cam=0` 零误差、冻结权重 SHA 不变），否则中止不训练。
- **过线标准（扩至 8 种子候选门槛，`Val1531` 3 种子均值）**：
  1. `d0 − dinf` 净增 **$\ge +4.0$ pp AP50** 且 **3/3 种子全正**；
  2. `d0` 3 种子均值显著高于 `B0 + DA-CMOLD-Lite`（`68.15%`）至少 **`+10.0` pp**（即 `≥ 78.15%` AP50）；
  3. 6 档浊度（`d0 → dinf`）门控严格单调递减，三档 OOD（`ood_d5_veil / ood_marine_snow / ood_mud_occlude`）门值 `< 0.02` 且 `AP50` 相对 `dinf` 零掉点（最大掉点 `≤ 0.10 pp`）。
- **停止条件**：任一种子出现 NaN、自检失败或 OOD 掉点超过 `0.5 pp` 立即停止排查；若未过线，如实保留 3 种子读数不盲目扩训。

## 5. 脚本与产物路径

- 训练入口：[tools/baselines/run_uxo_wave2_sonaraug_lite.py](../../tools/baselines/run_uxo_wave2_sonaraug_lite.py)
- 5090 启动脚本：[tools/baselines/run_uxo_wave2_sonaraug_lite_5090.sh](../../tools/baselines/run_uxo_wave2_sonaraug_lite_5090.sh)
- 5090 输出目录：`/root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/`
