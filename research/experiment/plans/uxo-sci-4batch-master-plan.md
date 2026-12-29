# UXO 声呐目标检测 · 冲 SCI 四批实验总体方案（Master Plan）

> **使用规则（供所有后续执行模型遵守）**：
> 1. 本文件是全项目四批 SCI 实验的总进度账本。**每完成一个子任务，立刻将 `[ ]` 改为 `[x]` 并用 `~~删除线~~` 划掉标题，同时附上实测结果文件路径与日期。**
> 2. **硬红线**：
>    - 原研究目录 `D:\agent_workspace\水下\声呐目标检测` 默认只读，严禁修改。
>    - **`Test885` 与 `Test1449` 在第一、二批全部冻结定型前严禁读取、严禁推理、严禁调参**；第三批仅做一次性记分。
>    - 所有新实验先写预登记（目的、唯一改动、对照、判定与停止条件），失败也保留日志与权重，不静默覆盖历史产物（如 `pilot/`）。
>    - 指标与口径必须分开标注：`Val1531` vs `Val885` vs `Test885` vs `Test1449`、pooled COCOeval vs 逐录音均值、3 种子 vs 8 种子、确定性 vs 非确定性。
> 3. **硬件分工**：
>    - **5090 D v2（24 GiB，主机 `workstation.example.invalid`，WSL 根目录 `/root/wzl/uxo-sonar-regime-fusion-lite/`）**：承接本总方案的全部四批实验（当前空闲，可多路并行）。
>    - **本机 RTX 5060 Ti（16 GiB）**：当前运行另一条线 `rgbs50-c2kd`，互不干扰。

---

## 总进度一览

| 批次 | 核心目标 | 所在考场 | 状态 | 预计 5090 耗时 | 对应执行分方案 |
|---|---|---|---|---|---|
| **第一批（核心闭环）** | 困难声呐考场打通“Z-score 去饱和蒸馏 + 校准 `DA-CMOLD-Lite`”8 种子主闭环 + 4 类规则基线 | `Train1445 / Val1531` | **进行中（已完成 1A 探路与 β/规则诊断，待执行 1B 8 种子）** | 剩余 ~1.0–1.5 小时（4 路并行） | [uxo-batch1b-8seed-b8-exec.md](uxo-batch1b-8seed-b8-exec.md) |
| **第二批（硬核消融与压力测试）** | 堵死 SCI 审稿人 4 大核心质疑（高温 KL / obj-only / LS；门控与融合头拆解；清水 vs 退化相机；扩展 OOD + 12 档连续浊度） | `Train1445 / Val1531` | 未开始 | ~4–6 小时 | 待第一批过闸门后出分方案 |
| **第三批（封存测试集一次性终评）** | 补全 `Test885` 10 档 + 扩展 OOD + 规则基线；正式开封 `Test1449` 做一次性全量评测并存预测 JSON | `Test885 & Test1449`（纯推理，零训练） | 封存待命 | ~30–50 分钟 | 待第一、二批冻结后出分方案 |
| **第四批（统计严谨性与效率审计）** | 8 种子配对检验、按类分层录音簇 Bootstrap 95% CI、逐声呐档/错类纠正四格表、参数量/FLOPs/FPS | 纯复算（零训练） | 未开始 | ~20 分钟 | 待第三批完成后出分方案 |

---

## 第一批：困难声呐考场（`Train1445 / Val1531`）主闭环

> **既有底座（已完成，勿重跑）**：确定性 8 种子（`seed 0..7`）声呐模型 `B0`（AP50 均值 ~46.22%）、`C1-orig`（−6.16）、`C1-zs`（+1.98，相对 `C1-orig` +8.15），以及清水光学教师 `Tcam`（Val1531 AP50 97.36%）。权重在 `runs/uxo-sonar-regime-kd-stage2/`。

- [x] ~~**1.1 训练零泄漏退化增强光学分支 `Bcam-deg-regime`（50 轮，Train1445）**~~
  - 完成日期：2026-12-15；Val1531 `d0` AP50 **92.69%**、mAP **75.42%**。产物：5090 `/root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/bcam-deg-regime/raw_epoch_9050steps.pth`。
- [x] ~~**1.2 双相机（`Tcam` 与 `Bcam-deg-regime`）Val1531 十档单模态退化曲线**~~
  - 完成日期：2026-12-15；20 项推理全部完成。产物：5090 `camera-sweep/{bcam-deg-regime,tcam}/`。
- [x] ~~**1.3 Val1531 固定框 Oracle-Cls 天花板诊断（seed 0–2 × 3 底座）**~~
  - 完成日期：2026-12-15；`B0` +23.04、`C1-orig` +21.10、`C1-zs` +20.33 AP50。产物：[oracle-cls-val1531.json](../../runs/uxo-sonar-regime-fusion-lite/oracle-cls-val1531.json)。
- [x] ~~**1.4 首轮 3 种子探路（`pilot/`，`β∈(0.20, 10.0), init=2.0`）**~~
  - 完成日期：2026-12-15；9/9 完训，五项硬件自检全过、门控严格单调且 OOD 零掉点，但学得 `β≈1.91–2.23` 停滞，`C1-zs` `d0–d2` 增益仅达 Oracle 的 32.6%（未过 50% 闸门，正确停机诊断）。产物：[scores.csv](../../paper/figures/availability/scores.csv)。
- [x] ~~**1.5 零训练 β 扫描（`0..20`）+ 4 类手工规则基线（10 档）诊断**~~
  - 完成日期：2026-12-15；确认根因为 `β` 停滞在 `~2.0`：零训练拉到 `β=8.0–10.0` 后，`B0 / C1-orig / C1-zs` `d0` 分别飙至 **71.45% / 56.27% / 64.96%**（达 Oracle 的 **77%–89%**），且碾压全部 5 组手工规则（最强 `Rule-Fixed-a060` 仅 56.48% / 44.68% / 54.33%，且在 `ood_d5_veil` 掉 1.9–5.3 点、`ood_marine_snow` 全部被骗到 `w=1.000`）。产物：[diag-rules-val1531.json](../../runs/uxo-sonar-regime-fusion-lite/diag-rules-val1531.json)、[diag_uxo_regime_fusion_beta_rules.py](../../tools/analysis/diag_uxo_regime_fusion_beta_rules.py)。
- [x] ~~**1.6 同步 seed 3–7 声呐权重至 5090 & 备齐 8 种子并行脚本与看板代码**~~
  - 完成日期：2026-12-15；24 份输入权重已齐备于 5090 `inputs/`；已写好 [queue_uxo_regime_fusion_8seed.py](../../tools/baselines/queue_uxo_regime_fusion_8seed.py)、[run_uxo_regime_fusion_8seed_5090.sh](../../tools/baselines/run_uxo_regime_fusion_8seed_5090.sh) 及看板改动（`dashboard/fusion_camera_probe.py`、`dashboard/monitor.py`）。
- [ ] **1.7 【当前执行】部署看板并启动 5090 4 路并行 8 种子校准主闭环（`8seed-b8`，`β∈(1.0, 12.0), init=8.0`，共 24 组）**
  - 执行手册：[uxo-batch1b-8seed-b8-exec.md](uxo-batch1b-8seed-b8-exec.md)。
- [ ] **1.8 回收 24 组末轮十档结果、补齐 8 种子规则基线与 Oracle-Cls，并做主闭环过关验收**
  - 验收门槛：5/5 CUDA 自检通过；7 档门控严格单调且 `|cast − d0| < 0.05`；3 档 OOD 门值 `< 0.02` 且零掉点；`B0` 与 `C1-zs` 的 `d0–d2` 增益 ≥ 50% Oracle；登记 `experiment/results.md` 与 `handoff.md`。

---

## 第二批：冲 SCI 硬核消融与扩展压力测试（全在 `Val1531` 完成）

- [ ] **2.1 消融 A：去饱和蒸馏机理补全（`Train1445 / Val1531`，同确定性配方，8 种子 `0..7`）**
  - `C1-highT`（标准 KL 调高温度，如 `τ=6` 或 `τ=10`）：证成不是简单拉高温度就能替代 Z-score；
  - `C1-obj-only`（只蒸馏 objectness、不蒸馏分类）：拆分分类 Z-score 项与 objectness 项的独立贡献；
  - `C1-ls`（纯声呐 + 标签平滑，不用教师）：排除“软标签正则化假象”。
- [ ] **2.2 消融 B：融合模块逐项拆解（固定 `C1-zs` 底座，8 种子，10 档）**
  - 门控拆解：完整 `DQE-v2` vs 去 `max_obj` 安全耦合的 `DQE-v1` vs 纯物理指标门控（重点对比 `ood_marine_snow` 谁被骗、谁稳住）；
  - 融合头拆解：`BayesianLogOddsGate`（对数几率空间） vs `ConvexClsGate`（概率凸组合） vs `TADF-Cls`（无约束残差） vs 固定权重融合（对比 AP50 / AP75 / mAP 与误报框数）。
- [ ] **2.3 消融 C：清水光学分支（`Tcam`） vs 退化增强光学分支（`Bcam-deg-regime`）接入同套动态融合**
  - 展示接 `Tcam` 时相机在 `d3` 暴跌误报而 `DQE-v2` 在 `d3` 即拦住毒害；接 `Bcam-deg-regime` 时 `d0–d4` 享更强增益且域外 OOD 精准断电止损。
- [ ] **2.4 消融 D：扩展未知域外（OOD）+ 12 档连续浊度压力测试（纯推理，零重训）**
  - 新增 3 种训练期零见过的真实水下光学失效：① 探照灯局部过曝/强反光、② 强运动模糊、③ 镜头半遮挡/局部污损；
  - 新增 12 档连续浊度曲线（门控响应曲线 + 精度对比曲线）。

---

## 第三批：双考场封存测试集一次性终评（仅在第一、二批全部定型冻结后执行）

> **冻结铁律**：进入本批前必须先产出 `freeze.json`（锁定所有权重 SHA-256、超参、推理脚本），测试集**只推理一次**，绝不据此回改任何超参或结构。

- [ ] **3.1 冻结定型模型族与推理协议，核对 Train/Val/Test 零重叠与权重哈希**
- [ ] **3.2 Benchmark I（6:2:2 `Test885`，已冻结 3 种子 `B0 + Bcam-deg + DA-CMOLD-Lite`）**
  - 补全此前缺失的 7 标准档 + 3 档 OOD + 扩展 OOD，以及 4 类手工规则基线，填满 `Test885` 多浊度主表。
- [ ] **3.3 Benchmark II（困难声呐考场 `Test1449`，20 条未见录音、79.5% 未见声呐档）**
  - 对冻结定型模型族（`B0`、`C1-orig`、`C1-zs`、`C1-zs + Rule-*`、`B0 + Lite`、`C1-zs + Lite`、清水相机对照）在 10 档 + 扩展 OOD 上一次性记分，并保存完整预测 JSON 供第四批复算。

---

## 第四批：统计检验、机理拆解与效率审计（纯复算，零训练）

- [ ] **4.1 双层统计检验（Val1531 & Test1449）**
  - 8 种子配对 t 检验与 95% CI（覆盖训练方差）；
  - 按类别分层录音簇 Bootstrap 95% CI（`B=2000`，覆盖录音抽样方差）。
- [ ] **4.2 逐声呐档 & 纠错四格拆解**
  - 在未见声呐档（如 `gray_fog` / `floor_ellipse` / `multipath_stripe`）统计“声呐错→融合改对” vs “声呐对→融合改错”的精确帧数与类别混淆矩阵。
- [ ] **4.3 同卡推理效率审计**
  - 统一在同卡实测单流、双流 + 规则、双流 + `DA-CMOLD-Lite` 的参数量、FLOPs 与 FPS，输出可直接进英文 SCI 的最终主表与图件。
