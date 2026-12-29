# 预登记：`UXO-Wave7-GenericAug-Lite` — 普通增强声呐底座 + `DA-BLOG` 在线门控融合（3 种子，`seed 0–2`）

> **实验代号**：`UXO-Wave7-GenericAug-Lite`（输出目录：`runs/uxo-sonar-regime-fusion-lite/wave7-generic-aug-lite/`）  
> **执行状态**：已完成 3/3 组完训回收、SHA-256 核验与 `Val1531` 汇总，全部 6 项预登记成功标准通过（`all_passed: true`，`d0 = 84.19% / +14.03 pp, 3/3 正`，三档 OOD 零掉点，`test_content_read = False`）；详见 [val1531_3seed_summary.json](../../runs/uxo-sonar-regime-fusion-lite/wave7-generic-aug-lite/val1531_3seed_summary.json) 与 [results.md](../results-2026-12-29.md)。  
> **协议约束**：严格遵守 `AGENTS.md` 硬规矩。原研究目录与既有 `8seed-b8` / `wave2-sonaraug-lite` / `wave7-sonaraug-audit` 产物全程只读不覆写；仅使用 `Train1445 / Val1531`（17 / 19 条互斥录音），**全程封存 `Test1449` 不读取、不记分（`test_content_read = False`）**。

---

## 1. 目的

Wave 7A 与 2026-12-28 敏感性核查（[coverage.md](../archive/uxo-sonaraug-paper-review/coverage.md)）表明，通用非声学图像增强 `generic-aug`（亮度/对比度抖动、加性高斯噪声、轻度高斯模糊）本身即可将跨声呐外观域纯声呐基线 `Val1531` 3 种子 `AP50` 从 `51.64%` 抬升至 `70.15%`（`+18.51 pp`），且去掉灰雾录音后与 `SonarAug`（`75.95%`）均值接近。

本实验直接回答审稿人与论文主线最关键的稳健性问题：**核心融合方法 `DA-BLOG`（`DQE-v2` + NMS 前 `BayesianLogOddsGate`）是否依赖特定的 `SonarAug` 配方？** 复用已完训并校验的 3 份 `generic-aug` 冻结权重，保持融合配方与超参一字不改，构建三档声呐底座的完整对照结构（`Val1531` 3 种子 `seed 0–2` 同口径）：

| 声呐底座（3 种子 `0–2`） | 纯声呐 `dinf` AP50 / mAP | 加入 `DA-BLOG` `d0` AP50 / mAP |
|---|---:|---:|
| `B0`（无增强，`8seed-b8` 已有） | `51.64% / 31.13%` | `68.15% / 38.91%`（`+16.51 pp`, 3/3） |
| **`GenericAug`（普通增强，本次待验证）** | **`70.15% / 40.49%`** | **待实测** |
| `B0-SonarAug`（`wave2-sonaraug-lite` 已有） | `75.95% / 44.91%` | `86.45% / 47.81%`（`+10.50 pp`, 3/3） |

---

## 2. 唯一改动

相对 `8seed-b8`（`B0 + DA-BLOG`）与 `wave2-sonaraug-lite`（`B0-SonarAug + DA-BLOG`）的 `seed 0–2`：

- **唯一改动**：冻结纯声呐底座替换为同种子 `Wave 7A` 的 `generic-aug` 末轮权重（`runs/uxo-sonar-regime-fusion-lite/wave7-sonaraug-audit/generic-aug/seed{0,1,2}/raw_epoch_9050steps.pth`）：
  - `seed0` SHA-256：`d4fd3c8a9c5530f8fefa5880cf785b2ceeb4119cd3b7e86e97480392e78749d1`（`AP50 77.79% / mAP 43.23%`）
  - `seed1` SHA-256：`0b70a8c5d9b5edb64808a433c4e7e5c04391e7c23dc375200d382e574a2ed541`（`AP50 71.55% / mAP 43.17%`）
  - `seed2` SHA-256：`eaa959cd9edad1d2ceb28f3879b5392396ea300f51d845ead3173002af5b481b`（`AP50 61.12% / mAP 35.05%`）
- **完全保持不变**：
  - 冻结退化增强光学支路 `bcam-deg-regime/raw_epoch_9050steps.pth`（SHA-256：`4ebeb585dfb1e70672a1286adf871ae27218ffddd17e9d0b250fe0487eff21d5`）；
  - 融合模块与参数量：原版 `DQE-v2`（6 维空域 `u_iqm` + 768 维颈部 + 4 维置信 + `g_conf`）+ NMS 前 `BayesianLogOddsGate`（`52,898` 可训参数，严格 $\Delta\text{Box}\equiv 0, \Delta\text{Obj}\equiv 0$）；
  - 训练配方与设备：RTX 5090 D v2，$\beta \in (1.0, 12.0), \beta_{\text{init}} = 8.0$，`son_cls_drop = 0.25`，`batch_size = 8`，`epochs = 20`（`3,620` 步），`AdamW(lr=3e-4, weight_decay=1e-3)`，`TRAIN_P25_LEVELS`（含 8% 通用 `noise_fail`，零 OOD 泄露），`num_workers = 0`，`pin_memory = False`；
  - 评估协议：`Val1531` 全部 10 档（`d0–d4, dinf, cast, ood_d5_veil, ood_marine_snow, ood_mud_occlude`）pooled COCOeval，另按 `seen / unseen / 排除灰雾` 子集做只读拆解。

---

## 3. 对照

1. **同权重黑屏基线（`dinf`）**：验证同权重 `d0 − dinf` 净增（且核验 `dinf` 精确等于对应冻结 `generic-aug` 纯声呐基线 `70.15% / 40.49%`）；
2. **弱底座与强底座对照（同 3 种子 `seed 0–2`）**：`8seed-b8` `B0 + DA-BLOG`（`d0 68.15% / +16.51 pp`）与 `wave2-sonaraug-lite` `B0-SonarAug + DA-BLOG`（`d0 86.45% / +10.50 pp`），检验 `DA-BLOG` 是否在不同强度、不同增强配方的底座上均提供稳定增量与 OOD 零毒害回退。

---

## 4. 判定标准与停止条件

- **前置闸门（必须全部通过才开训）**：
  - 通过 `da_cmold_phase27.cmd_selftest` 5 项 CUDA 数学断言（`selftest.json` `passed == true`：`trainable_params == 52898`，`dinf` / `camera_valid=False` / 高拉普拉斯纯噪声门值与输出误差均 `0.0`，`ΔBox == 0.0`，`ΔObj == 0.0`，step-0 后双底座权重最大变化 `0.0`）；
  - `Train1445`（17 录音）与 `Val1531`（19 录音）样本与录音重叠为 `0`，全部输入权重 SHA-256 精确对齐，`test_content_read == False`。
- **支持结论的成功标准（`Val1531` 3 种子均值与逐种子）**：
  1. `d0 − dinf` 净增 **$\ge +4.0$ pp `AP50`** 且 **3/3 种子全正**，同时 `mAP@[.5:.95]` 3/3 种子全正；
  2. `d0 → d1 → d2 → d3 → d4 → dinf` 6 档门控均值严格单调递减，且 `|g(cast) − g(d0)| ≤ 0.015`；
  3. 三档零训练 OOD（`ood_d5_veil / ood_marine_snow / ood_mud_occlude`）门值均 `< 0.02` 且相对 `dinf` 无显著掉点（每档均值掉点 `≤ 0.10 pp`）。
- **停止条件**：
  - 任一种子自检失败、出现 `NaN` / 非有限损失、权重哈希不符或 `dinf` 与已登记纯声呐 `generic-aug` 基线偏差超过 `0.05 pp` 时立即中止排查；
  - 3 种子完训并回收核验后即止步（不扩 8 种子、不触碰 `Test1449`），无论结论高低均如实登记至 `experiment/results.md`。

---

## 5. 脚本、托管与产物路径

- 训练脚本：[tools/baselines/run_uxo_wave7_generic_aug_lite.py](../../tools/baselines/run_uxo_wave7_generic_aug_lite.py)
- 5090 并发入口：[tools/baselines/run_uxo_wave7_generic_aug_lite_5090.sh](../../tools/baselines/run_uxo_wave7_generic_aug_lite_5090.sh)（三路并行 `seed 0, 1, 2` + 末尾 `wait`）
- 5090 持久计划任务：`UXOWave7GenericAugLite_20261228`（`LogonType=S4U, RunLevel=Highest`）
- 看板任务 ID：`wave7_generic_aug_lite_s0`、`wave7_generic_aug_lite_s1`、`wave7_generic_aug_lite_s2`
- 输出目录（5090 及回收本地）：`runs/uxo-sonar-regime-fusion-lite/wave7-generic-aug-lite/`
