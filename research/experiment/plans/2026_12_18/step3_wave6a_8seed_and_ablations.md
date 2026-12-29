# 第 3 步（Step A / Wave 6A）完整预登记方案：`DQE-Online-TTA-KD` 8 种子统计加固与审稿人必问对照

> **实验代号**：`UXO-Wave6A-8Seed-And-Ablations`  
> **所属路线**：[2026-12-18 连续落地路线图](README.md) → Wave 6 `GO` 后的第一加固波次（Step A）  
> **前置实测基础**：
> - Wave 5（离线同坐标空间蒸馏）已判定 `NO-GO` 并止损，确立静态离线蒸馏天花板；
> - Wave 6（`seed 0–2` 探路）6/6 硬判据全过判定 `GO`：`B0-SonarAug` 后 60% 黑水段 Episodic `+5.13 pp` / Continual `+5.78 pp`（3/3 正），`B0` Episodic `+9.75 pp` / Continual `+10.05 pp`（3/3 正），海洋雪与极浑面纱 `0/610` 更新、`0.00 pp` 零毒害。
> **状态**：预登记完成，未启动运行  
> **协议红线**：严格遵守 `AGENTS.md` 硬规矩。原研究目录只读；全程仅在 `Val1531`（19 条录音）上运行，**严禁读取 `Test1449`**（`test_content_read == False`, `new_test_read == False`）；适应期严格零 GT 输入；全部超参锁死为 Wave 6 已验证值（`lr=1e-3, anchor_lambda=0.1, gate_thr=0.35, fg_obj_thr=0.25, tau_z=2.0`），不在 `Val1531` 上调参。

---

## 一、研究目的（直击顶会/顶刊审稿人 4 大必问）

Wave 6 已在 `seed 0–2` 上证明 `DQE-Online-TTA-KD` 的核心有效性。在冻结协议进入 `Test1449` 盲测（Step C）和 `RGBS50` 跨数据集验证（Step B）之前，本波次一次性补齐 4 项审稿人必问的硬实证：

1. **统计显著性（A1）**：将 `B0-SonarAug` 与 `B0` 两底座的 5 组主对照全部拉齐 **8 种子（`seed 0–7`）**，输出 `df=7`（$t_{0.975,7}=2.3646$）配对 95% 置信区间，消除 3 种子小样本偶然性质疑；
2. **为什么必须靠跨模态 `DA-BLOG` 教师，而不是纯声呐 TTA？（A2）**：与主流单模态测试时适应基线（**Tent** 熵最小化、**Self-PL** 纯声呐自训练）同口径对比，证明声呐在未见外观域本身错类严重，单模态 TTA 只会放大错误先验，必须借助光学翻正；
3. **毒帧穿插打断时还能记住吗？（A3）**：验证真实交替水体流（`清水 ↔ 极浑面纱 / 海洋雪 → 黑水`），证明毒帧穿插时 `DQE-v2` 闸门精准跳过毒帧、既不污染权重也不抹除清水记忆，而无门控 TTA 被毒帧冲毁；
4. **潜入黑水前只需看几帧清水？（A4）**：固定后 60% 全黑评测段（921 帧）不变，扫描适应段清水帧数预算 $K \in \{1, 3, 5, 10, 15, \text{all } 40\%\}$，量化“极短清水窗口（0.2–1 秒）”下的快速记忆能力。

---

## 二、前置资产核验（零重训底座）

- **`B0-SonarAug + DA-BLOG`（8 种子本地全齐）**：`runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/b0-sonaraug-seed{0..7}/raw_epoch_20.pth`（已核验 8 份均存在）。
- **`B0 + DA-BLOG`（本地已有 `seed 0–2`，需同步 `seed 3–7`）**：从 5090 回收 `8seed-b8/b0-sonar-seed{3..7}/raw_epoch_20.pth` 至 `runs/uxo-sonar-regime-fusion-lite/8seed-b8/`，逐文件校验 `SHA-256` 与各自 `status.json` 严格一致。
- **已有 `seed 0–2` 结果直接复用**：`runs/uxo-sonar-regime-fusion-lite/wave6-online-tta/{sonaraug,b0}_seed{0..2}.json` 保留不覆盖；A1 仅补跑 `seed 3–7` 并与 `seed 0–2` 合并做 8 种子汇总。

---

## 三、四项子实验设计（全部复用同一后 60% 全黑评测段 921 帧）

### A1. 全 8 种子主闭环加固（`seed 0–7` × 2 底座）
- **完全沿用** [eval_uxo_wave6_online_tta.py](../../../tools/analysis/eval_uxo_wave6_online_tta.py) 的协议、超参和 4 项运行时硬断言（零 GT、10 组冻结模块 `max_delta == 0.0`、`Conv2d` 算子逐位等价、更新统计）。
- 补跑 `B0-SonarAug` `seed 3–7` 与 `B0` `seed 3–7` 的全量 5 组对照（`Frozen-Base`、`Ungated-TTA`、`NoAnchor-TTA`、`DQE-Online-TTA-KD`、`Oracle-Clear-DABLOG`）× Episodic（`d0 / ood_marine_snow / ood_d5_veil`）× Continual（正序 + 3 随机序 `101/202/303`）。
- 汇总输出 8 种子 `mean ± SD`、配对 `ΔAP50 / ΔmAP` 95% CI（`df=7`）及正种子数 `/8`。

### A2. 经典单模态 TTA 基线对照（`seed 0–7`，Episodic + Continual，`d0 → dinf`）
在完全相同的 `Val1531` 前 40% 适应段（610 帧，零 GT）→ 后 60% 全黑评测段（921 帧）上，增加 3 个标准单模态声呐 TTA 对照臂（均不使用相机输入，严格遵守 $\Delta\text{Box}\equiv 0,\;\Delta\text{Obj}\equiv 0$）：

| 基线臂名 | 可更新参数 | 在线优化目标（仅前景格点 $p_{0,\text{obj}}\ge 0.25$） | 对比目的 |
| :--- | :--- | :--- | :--- |
| **`Tent-ClsHead`** | `multi_level_conv_cls`（1,161 参数，与本文严格同参） | 分类概率 Shannon 熵最小化 $\mathcal{L}_{\text{ent}}(\mathbf{c}_S) + 0.1\|\theta-\theta_0\|_2^2$ | 严格同参数量对比：证明单模态熵最小化在错类声呐上无效/负迁移 |
| **`Tent-ClsBN`** | `multi_level_cls_convs` 中全部 BN 仿射参数（`weight/bias`，标准 Tent 范式，仍保持 $\Delta\text{Box}\equiv 0,\Delta\text{Obj}\equiv 0$） | 同上熵最小化 + 锚定正则 | 回应“标准 Tent 调 BN 而非末层权重”的审稿人追问 |
| **`Self-PL-TTA`** | `multi_level_conv_cls`（1,161 参数） | 用初始冻结声呐自身高置信预测（$\max_c \sigma(c_0)\ge 0.5$）构造软/硬伪标签自训练 + 锚定正则 | 剥离“伪标签自训练机制本身”与“`DA-BLOG` 跨模态纠错教师”的贡献 |

### A3. 混合交替毒帧流压力测试（Interleaved Stream，`seed 0–7`，Episodic + Continual）
将每条录音的前 40% 适应段（$N_r^{\text{adapt}}$ 帧，20–34 帧）按时间顺序等分为 4 段（各约 25%），构造两种更真实的交替退化流（后 60% 评测段仍为全黑 `dinf`）：
1. **流 1（`clear_veil_clear`）**：`前 25% d0 → 中间 50% ood_d5_veil → 后 25% d0` → 后 60% `dinf`；
2. **流 2（`snow_clear_veil`）**：`前 25% ood_marine_snow → 中间 50% d0 → 后 25% ood_d5_veil` → 后 60% `dinf`（最严苛：入黑前最后一段是极浑毒帧，检验无门控是否把前面学到的清水记忆彻底洗毁！）。

每条流同口径对比：`Frozen-Base`、`Ungated-TTA`、`DQE-Online-TTA-KD`。重点记录：
- 清水子段触发更新率 vs 毒帧子段触发更新率（预期毒帧子段更新率精确为 **`0.0%`**）；
- 后 60% 全黑段 `AP50 / mAP`（预期 `snow_clear_veil` 下 `Ungated-TTA` 显著劣于甚至低于 `Frozen-Base`，而 `DQE-Online-TTA-KD` 依然稳定取得大幅正增益）。

### A4. 极少清水帧预算敏感性扫描（Budget Sweep，`seed 0–7`，Episodic，`d0 → dinf`）
保持**后 60% 全黑评测段（921 帧）100% 不变**，在前 40% 适应段中仅向模型暴露 $K$ 帧清水样本（其余前段帧跳过不更新），扫描：
$$K \in \{0\;(\text{Frozen}),\; 1,\; 3,\; 5,\; 10,\; 15,\; \text{all } 40\%\;(\text{约 } 20\text{–}34\text{ 帧})\}$$
- **默认取帧口径（`last_k`）**：取入黑前最近的连续 $K$ 帧（模拟刚离开清水潜入黑水）；
- **稳健性对照（`first_k`，在 `seed 0–2` 上抽查即可）**：取录音开头前 $K$ 帧，确认收益不依赖特定帧位置。
- 输出 `K vs 黑水 AP50 / mAP` 饱和曲线数据（直接可用于论文主图 Fig. X）。

---

## 四、最小代码改动清单

不修改或覆盖现有 `wave6-online-tta/wave6_summary.json` 探路留证，增量扩展并分目录留证：
1. **新增或扩展脚本 `tools/analysis/eval_uxo_wave6a_ablations.py`**（复用 `eval_uxo_wave6_online_tta.py` 全部加载、断言与评测原语）：
   - 子命令 `--task expand8`：补跑 `seed 3–7` 并与已有 `seed 0–2` 合并生成 `wave6a_8seed_summary.json`；
   - 子命令 `--task unimodal-tta`：运行 `Tent-ClsHead`、`Tent-ClsBN`、`Self-PL-TTA`（`seed 0–7`），输出 `wave6a_unimodal_tta.json`；
   - 子命令 `--task interleaved`：运行 `clear_veil_clear` 与 `snow_clear_veil`（`seed 0–7`），输出 `wave6a_interleaved.json`；
   - 子命令 `--task budget-sweep`：运行 $K \in \{1, 3, 5, 10, 15, \text{all}\}$（`seed 0–7`），输出 `wave6a_budget_sweep.json`。
2. **算力与预计耗时**：
   - `A1`（补跑 `seed 3–7` × 2 底座）在本机 RTX 5060 Ti 约 40–50 分钟（或在空闲 RTX 5090 约 15–20 分钟）；
   - `A2 + A3 + A4`（单卡，支持特征/帧缓存复用）合计约 20–30 分钟。
   - **强烈建议**：若在 5090 上运行超过 15 分钟的长脚本，仍按 `AGENTS.md` 通过持久计划任务托管以防断连（注：本波次为纯测试时评测脚本，非模型训练任务；若在本机 WSL 前台/后台运行，按种子落盘断点 JSON，中断可无缝续跑）。
3. **输出目录**：`runs/uxo-sonar-regime-fusion-lite/wave6a-ablations/`（同时保留 `wave6-online-tta/` 历史探路证据不改动）。

---

## 五、判定标准（冻结进入 `Test1449` 盲测 Step C 的门槛）

全部 4 项均在 `Val1531` 8 种子上核验，达标即锁死全部超参，准备进入 Step B（`RGBS50`）与 Step C（`Test1449` 唯一一次盲测）：

1. **A1（8 种子显著性）**：`B0-SonarAug` 与 `B0` 上 `DQE-Online-TTA-KD` 在 Episodic 与 Continual（4 序均值）的配对 `ΔAP50` 95% CI 均**严格大于 0**（目标 `8/8` 或至少 `7/8` 正），且两档 OOD 8 种子全部 `0.00 pp` 零掉点；
2. **A2（跨模态必要性）**：`DQE-Online-TTA-KD` 在两底座上均显著超过全部 3 个单模态 TTA 基线（`Tent-ClsHead`、`Tent-ClsBN`、`Self-PL-TTA`），`ΔAP50` 优势 95% CI 不含零；
3. **A3（交替流防毒害）**：在 `snow_clear_veil` 最严苛交替流下，`DQE-Online-TTA-KD` 毒帧子段触发更新数严格为 `0`，后 60% 黑水段仍保持显著正增益，且大幅拉开与 `Ungated-TTA` 的差距；
4. **A4（小预算快适应）**：仅需 $K \le 10$ 帧清水即可回收全量 40% 适应段 $\ge 60\%$ 的黑水 `AP50` 增益（记录完整曲线，不因单一 $K$ 值调参）。

---

## 六、停止条件

- 任何运行时断言失败（检测到 GT 字段、冻结参数 `max_delta > 0.0`、算子等价差 `> 0.0` 或意外读取 `Test1449`）立即中止并排查；
- 若 5090 回收的 `b0-sonar-seed{3..7}/raw_epoch_20.pth` 中任意一份 SHA-256 与对应 `status.json` 不匹配，立即中止核查来源；
- 若 A2 中任意单模态 TTA 基线意外接近或超过 `DQE-Online-TTA-KD`，暂停进入 Step C，先做逐录音错误分解诊断原因。

---

## 七、可直接复制的 Agent 执行提示词

```text
请严格按预登记方案 `experiment/plans/2026_12_18/step3_wave6a_8seed_and_ablations.md` 执行 **Step A（Wave 6A：`DQE-Online-TTA-KD` 8 种子统计加固 + Tent/Self-PL 对照 + 混合交替毒帧流 + 清水帧数预算敏感性）**。

请先阅读：`AGENTS.md`、`handoff.md`、`experiment/plans/2026_12_18/step3_wave6a_8seed_and_ablations.md`，以及已有实现 `tools/analysis/eval_uxo_wave6_online_tta.py`。

执行要求与硬红线：
1. 原研究目录只读；全程仅在 `Val1531`（19 条录音）上运行，**严禁读取或评测 `Test1449`**（`test_content_read == False`, `new_test_read == False`）；严禁重新训练任何底座；全部超参锁死为 Wave 6 已验证值（`lr=1e-3, anchor_lambda=0.1, gate_thr=0.35, fg_obj_thr=0.25, tau_z=2.0`）。
2. 前置权重补齐与校验：先从 5090 同步本地缺失的 `runs/uxo-sonar-regime-fusion-lite/8seed-b8/b0-sonar-seed{3..7}/raw_epoch_20.pth`，并对全部 16 份权重（`b0-sonaraug-seed{0..7}` 与 `b0-sonar-seed{0..7}`）逐一核验 SHA-256 与各自 `status.json` 完全一致。
3. 新建 `tools/analysis/eval_uxo_wave6a_ablations.py`（复用 `eval_uxo_wave6_online_tta.py` 全部加载、4 项硬断言与评测原语，支持按种子断点续跑，不覆盖 `runs/uxo-sonar-regime-fusion-lite/wave6-online-tta/` 历史产物），依次完成 4 项子实验并将结果落盘至 `runs/uxo-sonar-regime-fusion-lite/wave6a-ablations/`：
   - **A1 (`expand8`)**：复用已有 `seed 0–2` JSON，补跑 `seed 3–7` 并合并生成两底座 8 种子汇总（含 `df=7` 95% CI 与正种子数 `/8`）；
   - **A2 (`unimodal-tta`)**：在两底座 8 种子上跑 `Tent-ClsHead`、`Tent-ClsBN`、`Self-PL-TTA`（Episodic + Continual `d0→dinf`，均锁死 ΔBox=0, ΔObj=0）；
   - **A3 (`interleaved`)**：在两底座 8 种子上跑 `clear_veil_clear` 与 `snow_clear_veil` 两种混合交替毒帧流（对比 `Frozen-Base`、`Ungated-TTA`、`DQE-Online-TTA-KD`，记录清水/毒帧子段各自更新次数）；
   - **A4 (`budget-sweep`)**：固定后 60% 全黑评测段（921 帧）不变，扫描 `K ∈ {1, 3, 5, 10, 15, all}` 帧（`last_k` 全 8 种子 + `first_k` 在 `seed 0–2` 抽查对照）。
4. 全部完成后按方案第五节逐条核对 4 项达标门槛，先用白话汇报核心数字与 8 种子 95% CI，同步更新 `experiment/results.md`、`handoff.md` 与 `runs/README.md`、`tools/analysis/README.md`。
```
