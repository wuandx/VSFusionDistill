# 第 4 步（Step C）完整预登记方案：UXO `Test1449`（含 `clean-13`）唯一一次 8 种子在线自蒸馏盲测封顶

> **实验代号**：`UXO-Wave6C-Test1449-OneShot-Blind-Eval`  
> **所属路线**：[2026-12-18 连续落地路线图](README.md) → Step A 超参正式冻结后的 UXO 终局一次性盲测（Step C）  
> **前置冻结依据**：
> - Wave 6 与 Wave 6A（Step A）已在 `Val1531` 完成全部方法验证、单模态基线对照、交替流与预算消融（全程 `test_content_read == False`）；
> - 全部在线自蒸馏超参**一字不改正式冻结**：仅更新声呐分类头末端 `multi_level_conv_cls`（`1,161` 参数，`ΔBox ≡ 0, ΔObj ≡ 0`），`lr = 1e-3`（Adam）、`anchor_lambda = 0.1`、`gate_thr = 0.35`、`fg_obj_thr = 0.25`、`tau_z = 2.0`、录音内按帧号升序**前 40% 适应段（零 GT）→ 后 60% 全黑（`dinf`, `v_cam=0`）纯声呐评测段**。
> **状态**：预登记完成，未启动运行  
> **协议红线（`AGENTS.md` 硬规矩 7）**：
> 1. **只看完成模型的唯一一次盲测分数**：严禁根据 `Test1449` 分数反悔修改任何超参、门限、切分比例或网络结构；
> 2. **防覆写铁律**：若输出汇总 JSON 已存在，脚本必须直接退出拒绝覆盖（`Refusing to overwrite existing one-shot summary`）；
> 3. **适应期零 GT 硬断言**：测试集前 40% 适应段输入字典严禁包含任何真值字段，GT 仅用于后 60% 全黑评测段的最终离线 COCOeval 记分。

---

## 一、盲测目的与范围

在从未参与过训练、选模、超参设定或消融诊断的 **20 条独立留出测试录音 `Test1449`（1,449 对样本，未见声呐外观域占 79.5%）** 及其严格隔离一切早期开发血缘的 **13 条纯净测试录音子集 `clean-13`（885 对样本）** 上，对已锁死的 `DQE-Online-TTA-KD` 执行唯一一次 8 种子（`seed 0–7`）端到端测试时在线自蒸馏盲测，锁定论文 UXO 主实验终局大表。

---

## 二、冻结模型与录音切分口径

1. **两套冻结 8 种子底座（共 16 份权重，运行前逐一校验 SHA-256 与 `status.json` 一致）**：
   - **主底座（带声学增强）**：`runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/b0-sonaraug-seed{0..7}/raw_epoch_20.pth`
   - **对照底座（无声学增强）**：`runs/uxo-sonar-regime-fusion-lite/8seed-b8/b0-sonar-seed{0..7}/raw_epoch_20.pth`
2. **数据与录音互斥前置核验**：
   - 复用 `tools/baselines/score_uxo_regime_8seed_test1449.py` 的 `load_test1449_and_clean13()`，自动核验 `Train1445 / Val1531 / Test1449` 样本重叠为 `0`、录音重叠为 `0`（17 / 19 / 20 条录音两两无交集）。
3. **录音内确定性时间切分（与 `Val1531` 100% 同规则）**：
   - 对 `Test1449` 的每条测试录音 $r$（共 20 条），按 `sample_id` 末尾帧号严格升序排列，取 `n_adapt = int(len(frames_r) * 0.4)`（与 `eval_uxo_wave6_online_tta.py` 切分函数逐字一致）：
     - 前 40% 为在线适应段 $\mathcal{S}_r^{\text{adapt}}$（零 GT）；
     - 后 60% 为全黑纯声呐评测段 $\mathcal{S}_r^{\text{eval}}$（强制 `dinf`, `v_cam=0`，关闭参数更新）。
   - **同一次推理双口径记分**：
     - **Episodic 模式**：每条录音独立重置权重后，收集全部 20 条录音后 60% 预测做 **`Test1449`（20 录音后 60%）** pooled COCOeval（含 `all / seen / unseen` 子组），并直接从中过滤出属于 `clean-13` 那 13 条录音的后 60% 预测做 **`clean-13`（13 录音后 60%）** pooled COCOeval（零额外重复适应，严格同一次运行）；
     - **Continual 模式**：为严格防止非 `clean-13` 录音在连续流中向 `clean-13` 传递跨录音信息，分别独立跑 **`Test1449` 20 录音连续流** 与 **`clean-13` 13 录音独立连续流**（均测按录音名升序的正序 + 固定种子 `101, 202, 303` 的 3 个随机录音序，报 4 序均值与 3 随机序均值）。

---

## 三、一次性盲测实验矩阵（8 种子 `seed 0–7` × 2 底座）

聚焦论文终局主表最核心的 **5 个代表臂**（不再跑已在 `Val1531` 拆解完毕的细枝消融，保持盲测高度克制）：

| 编号 | 臂名 | 机制定义（超参全部冻结） | 评测流制与适应段场景 |
| :---: | :--- | :--- | :--- |
| **1** | `Frozen-Base` | 不适应，纯声呐直接评测后 60% 全黑段 | 基准下界 |
| **2** | `Tent-ClsHead` | 同 `1,161` 参数单模态熵最小化 + 锚定正则（无相机输入） | Episodic `d0` + Continual `d0`（4 序） |
| **3** | `Ungated-TTA` | 去掉 `DQE-v2` 闸门（强制 $g_{\text{eff}}\equiv 1$）+ 锚定正则 | Episodic (`d0`, `ood_marine_snow`, `ood_d5_veil`) + Continual (`d0`, `ood_d5_veil`) |
| **4** | **`DQE-Online-TTA-KD`（本文）** | 冻结 `DA-BLOG` 教师 + `DQE-v2` 硬闸门（$\tau_{\text{tta}}=0.35$）+ 前景 Z-Score KL + 锚定正则 | Episodic (`d0`, `ood_marine_snow`, `ood_d5_veil`) + Continual (`d0`, `ood_marine_snow`, `ood_d5_veil`) |
| **5** | `Oracle-Clear-DABLOG` | 后 60% 评测段仍提供清水 `d0` 相机跑静态 `DA-BLOG` | 理论单帧融合上界 |

---

## 四、最小代码清单与防差错闸门

1. **新建一次性记分脚本 `tools/baselines/score_uxo_wave6c_test1449.py`**：
   - 复用 `eval_uxo_wave6_online_tta.py` 与 `eval_uxo_wave6a_ablations.py` 的核心类与全部 4 项运行时硬断言（零 GT 输入拦截、10 组冻结模块 `max_frozen_delta == 0.0`、`Conv2d` 算子逐位等价、更新帧统计）；
   - 复用 `score_uxo_regime_8seed_test1449.py` 的 `load_test1449_and_clean13()` 与 SHA-256 前置校验；
   - **硬防覆写锁**：启动时若 `runs/uxo-sonar-regime-fusion-lite/wave6c-test1449/test1449_8seed_summary.json` 已存在，立即报错退出；支持按单种子临时缓存 `seed_{0..7}.json` 以防进程意外中断，最终汇总生成后写入不可覆写的 `test1449_8seed_summary.json`。
2. **输出目录**：`runs/uxo-sonar-regime-fusion-lite/wave6c-test1449/`。
3. **预计耗时**：本机 RTX 5060 Ti 约 **25–35 分钟**（或空闲 RTX 5090 约 **10–15 分钟**）。
4. **登记规则**：无论盲测分数高低，**一字不改如实登记**至 `experiment/results.md` 与 `handoff.md`，绝不据此回调任何模型参数。

---

## 五、可直接复制的 Agent 执行提示词（Step C）

```text
请严格按预登记方案 `experiment/plans/2026_12_18/step4_stepC_uxo_test1449_oneshot_blind_eval.md` 执行 **Step C（Wave 6C：UXO `Test1449` 与 `clean-13` 唯一一次 8 种子在线自蒸馏盲测记分）**。

请先阅读：`AGENTS.md`、`handoff.md`、`experiment/plans/2026_12_18/step4_stepC_uxo_test1449_oneshot_blind_eval.md`，以及参考代码 `tools/baselines/score_uxo_wave2c_sonaraug_test1449.py`、`tools/baselines/score_uxo_regime_8seed_test1449.py`、`tools/analysis/eval_uxo_wave6_online_tta.py` 和 `tools/analysis/eval_uxo_wave6a_ablations.py`。

执行要求与硬红线：
1. 原研究目录只读；严格执行“唯一一次完成模型记分”规则：全部超参一字不改锁死为 `Val1531` 冻结值（仅更新 `multi_level_conv_cls` 1,161 参数，`lr=1e-3, anchor_lambda=0.1, gate_thr=0.35, fg_obj_thr=0.25, tau_z=2.0`，前 40% 适应 → 后 60% 全黑 `dinf` 评测），**严禁根据测试集输出调整任何参数或重跑选优**；若最终汇总 `runs/uxo-sonar-regime-fusion-lite/wave6c-test1449/test1449_8seed_summary.json` 已存在则必须拒绝覆盖。
2. 前置校验：核验 `Train1445 / Val1531 / Test1449` 样本与录音零重叠，并逐一校验全部 16 份冻结权重（`wave2-sonaraug-lite/b0-sonaraug-seed{0..7}` 与 `8seed-b8/b0-sonar-seed{0..7}`）的 SHA-256 与各自 `status.json` 完全一致。
3. 新建 `tools/baselines/score_uxo_wave6c_test1449.py`，完整保留 4 项运行时硬断言（前 40% 适应段严禁包含任何 GT 字段、10 组冻结模块 `max_frozen_delta == 0.0`、`Conv2d` 前向逐位等价、更新/跳过帧统计）。
4. 在两套底座全 8 种子（`seed 0–7`）上一次性跑完方案第三节规定的 5 个代表臂（`Frozen-Base`、`Tent-ClsHead`、`Ungated-TTA`、`DQE-Online-TTA-KD`、`Oracle-Clear-DABLOG`），同时输出 **`Test1449`（20 录音后 60%）** 与 **`clean-13`（13 纯净录音后 60%，Continual 模式独立在 13 录音内流转以防跨子集信息传递）** 的 `AP50`、`mAP@[.5:.95]`、`all / seen / unseen` 子组、8 种子 `mean ± SD`、`df=7` 配对 95% CI 及正种子数 `/8`。
5. 如实将一次性盲测结果落盘至 `runs/uxo-sonar-regime-fusion-lite/wave6c-test1449/`，先用白话汇报核心盲测数字，并同步更新 `experiment/results.md`、`handoff.md`、`runs/README.md` 与 `tools/baselines/README.md`。
```
