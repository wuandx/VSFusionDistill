# 阶段 2：足量重复的跨模态蒸馏比较（`uxo-sonar-regime-kd-stage2`）

## 2026-12-14 · 运行已结束

[队列](queue-state.json) 24/24 正常退出，24 份末轮文件的 SHA-256 均与状态一致。[最终分析](final-analysis.json) 两项主比较均无法判定。[中检](interim-2.1.json) 实际使用 6 对，晚于原定的 3 对。下方保留启动时的待办和过程记录，队列无需再启动。


**状态：24 次运行已于 2026-12-13 启动**，同卡串行，预计约 10.9 小时。预登记 [experiment/plans/uxo-sonar-regime-kd-stage2.md](../../experiment/plans/uxo-sonar-regime-kd-stage2.md)，启动记录见其第 15 节。

## 已有产物

| 文件 | 内容 |
|---|---|
| [queue.log](../../ARTIFACTS.md#workflow-local-artifacts) | 队列进度：每个臂的 start / done / failed |
| [queue-state.json](queue-state.json) | 每臂状态、起止时间、耗时、退出码 |
| `logs/<臂名>.log` | 每臂训练日志 |
| [determinism-gate.json](determinism-gate.json) | 2026-12-13 闸门 2、3 留证。脚本 [tools/analysis/uxo_sonar_regime_kd_determinism_gate.py](../../tools/analysis/uxo_sonar_regime_kd_determinism_gate.py) |
| [gates.json](gates.json) | 2026-12-13 闸门 1、4、5、6、7 留证与逐项判定。脚本 [tools/analysis/uxo_sonar_regime_kd_stage2_gates.py](../../tools/analysis/uxo_sonar_regime_kd_stage2_gates.py) |
| [preflight.json](preflight.json) | 闸门 1 与 step-0 冒烟，沿用阶段 1 `preflight` 子命令，`--report` 指到本目录 |
| [kd-activity-probe.json](kd-activity-probe.json) | 闸门 6，400 步 × 两套 KD |

阶段 1 的 `preflight.json` 与 `kd-activity-probe.json` 未被覆盖。

## 闸门 2、3 结论（2026-12-13）

**闸门 2 通过**：两套 KD 各自同命令同 seed 跑两次，末轮权重 SHA-256 逐位一致（`orig` `ca6e907c8b1a69a1…`、`zs` `58db7d9698231653…`），逐轮损失一致，`use_deterministic_algorithms(True, warn_only=True)` 零告警。

**闸门 3 通过**：每轮 33.0 / 31.7 s（确定性）对 29.1 / 28.0 s（非确定性），开销 1.133×，上限 1.5×。

**分支判定：走确定性分支** —— 24 次运行全部重跑，阶段 1 读数不并表；成本修订为 10.9 小时。

闸门 2/3 的临时权重已删除（确定性下可逐位复现，SHA 留在 `determinism-gate.json`）。

## 闸门 1、4、5、6、7 结论（2026-12-13）

**全部通过**，七条闸门无剩余。逐项证据见 [gates.json](gates.json) 与[预登记第 14 节](../../experiment/plans/uxo-sonar-regime-kd-stage2.md)。

| 闸门 | 判定 | 关键证据 |
|---|---|---|
| 1 | 通过 | 样本重叠 0；录音 17 / 19 / 20 三两无交集 |
| 4 | 通过 | `Tcam` `fb29b391…d58e5` 与阶段 0 一致；每臂首尾各存一次哈希，不一致即中止 |
| 5 | 通过 | 教师缓存 `039a29c2…92811a` 与阶段 1 一致；覆盖 1,445 / 1,445 |
| 6 | 通过 | 首次 KD 激活步 `orig` 9、`zs` 6（判据 ≤ 20）；KD 单独梯度范数 16.09 / 2.05 |
| 7 | 通过 | `yolox_s_coco.pth` `4592a793…492760`；未引用任何 6:2:2 权重；24 个臂目录均不存在 |

## 待办

**闸门已全部通过。** 队列跑完第 9 个臂（`c1-zs-seed2`）后做 2.1 中期检查：实测各臂成对差 SD σ_d，按预登记第 7 节公式重算最小可检出效应；若某臂 > 15 点，把该臂剩余 seed 写进 `queue-stop.txt` 并报告「以可行算力不可判定」，不加大预算。全部跑完后按第 6、7 节出判定报告。

## 不可比边界

本目录的读数与 6:2:2 既有读数（`B0 63.53 / 97.06 / 76.04`、`Val885` 七档、`Bcam-deg`、`B1*`）、label-budget 线的 `Val725` 蒸馏结果，以及阶段 1 的读数**均不可比**。详见预登记第 9 节。
