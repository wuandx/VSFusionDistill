# 2026-12-18 后续研究完整连续落地路线图（第 0 步 → Wave 5/6/6A → Step C 盲测封顶 & Step B 双数据集闭环）

> **当前总进展（2026-12-19 21:40）**：
> - **第 0 步（已完成）**：[PGFDet 源码精读](../../../ARTIFACTS.md#workflow-local-artifacts) —— 确认零撞车，且无 OOD 零毒害回退与在线时序记忆。
> - **第 1 步 / Wave 5（已完成 → `NO-GO` 止损）**：[step1_wave5_spatial_dablog_kd.md](step1_wave5_spatial_dablog_kd.md) —— 结合 `Wave 2D` 彻底封口离线静态蒸馏天花板。
> - **第 2 步 / Wave 6（已完成 → `GO` 6/6 全过）**：[step2_wave6_dablog_online_tta_kd.md](step2_wave6_dablog_online_tta_kd.md) —— 3 种子探路打通 `DQE-Online-TTA-KD`。
> - **第 3 步 / Step A · Wave 6A（已完成 → 8 种子主闭环与单模态对比全 `8/8` 胜出，超参正式冻结）**：[step3_wave6a_8seed_and_ablations.md](step3_wave6a_8seed_and_ablations.md) —— `B0-SonarAug` `+5.90 / +6.73 pp`（8/8 正），`B0` `+10.72 / +11.56 pp`（8/8 正），12/12 场 `8/8` 完胜全部负迁移的 `Tent / Self-PL` 基线，OOD `0.00 pp` 零毒害，`K=1..all` 预算曲线全线 `8/8` 单调递增。
> - **最后两块成文拼图（均已预登记并附一键提示词，可按序或并行推进）**：
>   1. **第 4 步 / Step C（UXO 终局封顶，~30 分钟）**：[step4_stepC_uxo_test1449_oneshot_blind_eval.md](step4_stepC_uxo_test1449_oneshot_blind_eval.md) —— `Test1449`（20 录音）& `clean-13`（13 录音）唯一一次 8 种子盲测；
>   2. **第 5 步 / Step B（跨数据集第二支柱，本机 WSL ~2 小时）**：[step5_stepB_rgbs50_longstream_online_tta.md](step5_stepB_rgbs50_longstream_online_tta.md) —— `RGBS50` 7 类 10 条长视频序列 `Wave 3 DA-BLOG + Wave 6B Online TTA-KD` 零调参跨数据集验证（已提前排查并标注 `val.jsonl / val-camera.jsonl` 字段关联修复）。

---

## 一、全链路 5 步总表

| 序号 | 方案文件 | 核心任务 | 状态 / 关键结论 |
| :---: | :--- | :--- | :--- |
| **0** | [PGFDet 精读](../../../ARTIFACTS.md#workflow-local-artifacts) | 撞车核查与外参/OOD 对比 | **已完成**（零撞车） |
| **1** | [step1_wave5_spatial_dablog_kd.md](step1_wave5_spatial_dablog_kd.md) | 同坐标离线空间蒸馏 3 种子探路 | **已完成 → `NO-GO` 止损**（`vs SelfKD -0.25 pp`） |
| **2** | [step2_wave6_dablog_online_tta_kd.md](step2_wave6_dablog_online_tta_kd.md) | `DQE-Online-TTA-KD` 3 种子探路 | **已完成 → `GO` 6/6 全过** |
| **3 (Step A)** | [step3_wave6a_8seed_and_ablations.md](step3_wave6a_8seed_and_ablations.md) | 8 种子加固 + Tent/Self-PL + 交替流 + 帧预算曲线 | **已完成 → 超参正式冻结**（A1/A2 全 `8/8` 胜出） |
| **4 (Step C)** | [step4_stepC_uxo_test1449_oneshot_blind_eval.md](step4_stepC_uxo_test1449_oneshot_blind_eval.md) | **UXO `Test1449` & `clean-13` 唯一一次 8 种子盲测** | **已预登记，待执行**（~30 分钟拿终局主表） |
| **5 (Step B)** | [step5_stepB_rgbs50_longstream_online_tta.md](step5_stepB_rgbs50_longstream_online_tta.md) | **`RGBS50` 7 类长时序流 `DA-BLOG + Online TTA-KD`** | **已预登记，待执行**（本机 WSL ~2 小时，禁传 5090） |

---

## 二、推荐执行顺序与资源分配

- **最稳顺序（单机串行，零显存争抢）**：
  1. 先跑 **第 4 步（Step C：`Test1449` 唯一一次盲测）** —— 仅需 ~30 分钟，趁超参刚冻结立刻把 UXO 终局盲测表落袋为安；
  2. 再在本机 WSL 跑 **第 5 步（Step B：`RGBS50` 阶段 B1 + B2）** —— 约 2 小时拿齐第二个数据集的长视频流闭环；
- **双机并行（最快，总墙钟时间 ~2 小时全收官）**：
  - 把 **Step C** 放到空闲 5090 上跑（5090 上已有 UXO 数据与权重，10–15 分钟跑完回收）；
  - 同时在**本机 WSL RTX 5060 Ti** 上跑 **Step B（`RGBS50`）**（严守不向 5090 传 RGBS50 图像的规则，两机互不干扰！）。
- 两步全部收官后，即可直接落笔撰写以 **`DQE-Online-TTA-KD`** 为核心的独立新论文初稿与图表。

---

## 三、一键执行提示词直达

- **第 4 步（Step C · UXO `Test1449` 唯一一次 8 种子盲测）**：[点击跳转提示词](step4_stepC_uxo_test1449_oneshot_blind_eval.md#五可直接复制的-agent-执行提示词step-c)
- **第 5 步（Step B · `RGBS50` 7 类长时序流双阶段连续执行）**：[点击跳转提示词](step5_stepB_rgbs50_longstream_online_tta.md#五可直接复制的-agent-执行提示词step-b)
