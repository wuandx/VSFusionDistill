# Wave 6A 验证结果复核 · 2026-12-19

**结论：保留现有超参，维持 `STOP_DIAGNOSTIC_REQUIRED`，暂缓 Step C。** A1、A2 达到预登记要求。A3 的关键交替流中，DQE 落后于 Ungated。A4 在每条录音最多 10 个清水样本的限制下，两套底座均未达到 60% 回收率。可以报告这两项局限并另行登记后续研究，原判定保留。

[第 5 节预登记](../../plans/2026_12_18/step3_wave6a_8seed_and_ablations.md#L82) · [原判定](../../../runs/uxo-sonar-regime-fusion-lite/wave6a-ablations/wave6a_gate_verdict.json) · [本次逐种子配对差、区间、计数和指纹](audit.json)

## 复核范围

从 [Wave 6 的种子 0–2](../../../runs/uxo-sonar-regime-fusion-lite/wave6-online-tta/) 和 [Wave 6A 分任务结果](../../../runs/uxo-sonar-regime-fusion-lite/wave6a-ablations/) 读取 64 份逐种子 JSON。核验了 16 份实际权重的 SHA-256、各任务冻结基线一致性、A4 全量与 A1 Episodic 的一致性。复算基于已有的 pooled COCOeval 分数，未从检测框重跑 COCOeval，未训练或新增测试集记分。

按 [Val 清单](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212/val.txt) 逐录音排序，前 40% 向下取整共 610 帧，后段 921 帧中 `seen` 242 帧、`unseen` 679 帧。下表给出后段 AP50，差值单位为百分点（pp）。Episodic 每条重置，Continual 每个种子先取正序与三种置换的平均，再对同种子差值计算双侧 95% 配对 t 区间。8 种子共用这 19 条录音和同一份光学支路权重。区间只刻画固定录音和相机条件下的种子差异。各组对比也共享样本。

## A1 主效果成立，保护效果取决于退化条件

| 底座 | 模式 | Frozen → DQE | 相对 Frozen 的差值和 95% 区间 | DQE − Ungated | DQE − NoAnchor |
|---|---|---:|---:|---:|---:|
| B0-SonarAug | Episodic | 76.17% → 82.07% | +5.90 [3.76, 8.03] | −0.37 | −1.08 |
| B0-SonarAug | Continual | 76.17% → 82.90% | +6.73 [4.42, 9.03] | +0.04 | +1.14 |
| B0 | Episodic | 44.77% → 55.49% | +10.72 [8.15, 13.29] | −1.47 | −1.25 |
| B0 | Continual | 44.77% → 56.33% | +11.56 [8.10, 15.01] | −2.60 | +0.75 |

- 四组相对 Frozen 均 8/8 正，单看新增种子 3–7 也均为 5/5 正。按表顺序，mAP@[.5:.95] 平均提升 +1.51、+1.62、+4.18、+4.62 pp。强底座两组 mAP 均为 7/8 正。
- 前段有光学输入，后段相机人为置黑，仅使用声呐。强底座相对 Frozen 的增量，分别是持续提供清水图像的融合参照增量的 69.28% 和 79.01%。该参照 AP50 为 84.68%，这是实测参照值，未证明是上界。
- 两种[合成退化](../../../tools/baselines/da_cmold_phase2.py#L665)各自占满前段时，DQE 每个种子和顺序都为 0/610 更新，指标与 Frozen 相同。[补跑实现](../../../tools/analysis/eval_uxo_wave6a_ablations.py#L257)在零更新且权重零漂移时复用冻结分数。极浑面纱使 Ungated 均值下降 7.03–11.45 pp，海洋雪下 Ungated 均值反而增加 0.15–0.80 pp。两种退化的损害程度不同。
- 强底座 Continual 的 `seen` 为 +0.0319 pp，区间 [−0.0255, +0.0893]，3 个种子略降。评测在每条录音自身前段适应后进行，未在最后回测早先录音。可表述为“流中 seen 均值基本持平”。

## A2 胜过三种实现，未证实不可替代

[单模态对照](../../../runs/uxo-sonar-regime-fusion-lite/wave6a-ablations/wave6a_unimodal_tta.json)的 12 组总体平均差均为负。改看 `unseen` 后有 **5/12 组均值为正**。下表每格为相对 Frozen 的 AP50 差，顺序为“全体 / unseen”。

| 底座与模式 | Tent-ClsHead | Tent-ClsBN | Self-PL-TTA |
|---|---:|---:|---:|
| B0-SonarAug Episodic | −0.22 / +1.98 | −2.66 / −1.26 | −0.67 / +0.53 |
| B0-SonarAug Continual | −3.55 / −2.07 | −3.62 / −2.03 | −0.64 / +0.78 |
| B0 Episodic | −3.45 / −0.98 | −2.16 / −0.14 | −0.85 / +0.47 |
| B0 Continual | −5.34 / −1.75 | −2.21 / −0.05 | −1.83 / +0.56 |

这五个正均值的区间均跨零。DQE 相对三臂在全体上领先 +6.12 至 +16.90 pp，在 unseen 上领先 +7.56 至 +15.98 pp，两种口径下的 12 组配对均 8/8 正。结论限于[项目实现](../../../tools/analysis/eval_uxo_wave6a_ablations.py#L443)，其中 Tent-ClsBN 只动分类分支的 BN，适应时用前景加权熵和锚定正则。现有 AP 无法验证“降熵锁死错误类别”的因果链。

## A3 退化帧更新为零，关键流的相对优势未通过

[交替流](../../../runs/uxo-sonar-regime-fusion-lite/wave6a-ablations/wave6a_interleaved.json)两种次序中，DQE 都没有在退化帧更新。表中是 **DQE − Ungated** 的 AP50 差和区间，末列为正差种子数。

| 交替流 | 底座 | 模式 | 差值 [95% 区间] | 正差 |
|---|---|---|---:|---:|
| clear_veil_clear | B0-SonarAug | Episodic | +1.14 [0.09, 2.19] | 7/8 |
| clear_veil_clear | B0-SonarAug | Continual | +0.20 [−1.07, 1.46] | 3/8 |
| clear_veil_clear | B0 | Episodic | +2.24 [1.53, 2.94] | 8/8 |
| clear_veil_clear | B0 | Continual | +3.91 [2.05, 5.76] | 8/8 |
| snow_clear_veil | B0-SonarAug | Episodic | −0.50 [−0.86, −0.14] | 1/8 |
| snow_clear_veil | B0-SonarAug | Continual | −2.32 [−3.10, −1.55] | 0/8 |
| snow_clear_veil | B0 | Episodic | −0.71 [−1.01, −0.41] | 0/8 |
| snow_clear_veil | B0 | Continual | −1.57 [−3.21, 0.06] | 2/8 |

相对 Frozen，八组均值都为正。其中强底座 `clear_veil_clear` Continual 为 +2.42 pp，7/8 正，种子 2 为 −0.53 pp。其余七组 8/8 正。

**对原交接中“机制已定位”的更正**

1. [has_fg](../../../tools/baselines/da_cmold_phase27.py#L122) 控制相机是否修正冻结教师的类别分数。即使该修正为零，学生仍可能向冻结声呐教师学习并执行更新。[训练步计数](../../../tools/analysis/eval_uxo_wave6a_ablations.py#L797)显示，`snow_clear_veil` 的 298 个退化帧中，Ungated 两套底座平均执行 296.875 和 256 次更新。原“209/298”缺少可复核的逐帧相机统计，不能换算成跳过更新的比例。
2. [教师目标](../../../tools/analysis/eval_uxo_wave6_online_tta.py#L545)、[跳帧和损失系数](../../../tools/analysis/eval_uxo_wave6a_ablations.py#L804)同时变化，Adam 学习率同为 0.001。把门值设为 1 不能直接换算成 1.6 倍实际步长。
3. [补充诊断](../../../runs/uxo-sonar-regime-fusion-lite/wave6a-ablations/a3_mechanism_diag.json)仅有种子 0–2，两个原始臂与 Episodic 的读数吻合。DQE − StepMatched 在强底座为 −0.40 [−2.31, +1.50] pp，在 B0 为 +0.10 [−1.46, +1.66] pp，两者均只赢 1/3。尚无足够证据区分各因素，更不能解释四序均值。

## A4 10 帧未过，15 帧是首个实测均值过线点

[预算曲线](../../../runs/uxo-sonar-regime-fusion-lite/wave6a-ablations/wave6a_budget_sweep.json)以每条录音最后 K 个清水样本的平均 AP50 增益，除以同底座全量前段的平均增益。分母与 A1 的清水融合参照不同。

| 底座 | K=1 | K=3 | K=5 | K=10 | K=15 | 全量 |
|---|---:|---:|---:|---:|---:|---:|
| B0-SonarAug | 15.54% | 32.42% | 43.35% | 59.37% | 75.02% | 100% |
| B0 | 11.62% | 25.48% | 34.40% | 49.36% | 62.12% | 100% |

- K=10 距 60% 分别差 0.63、10.64 个百分点。`first_k` 仅抽查 3 种子，原汇总为 63.27% 和 42.94%，不能替代主口径。原脚本先舍入增益再相除，直接用原数复算可能差 0.01 个百分点。
- 每个实测点相对 Frozen 均为 8/8 正。均值严格递增，强底座种子 2 从 K=1 的 84.2639% 降到 K=3 的 84.2033%。K=15 时 B0 只有 4/8 个种子各自达到 60%。未测 K=11–14。
- [取样代码](../../../tools/analysis/eval_uxo_wave6a_ablations.py#L1714)选的是配对清单中的样本。K=1 对应 19 条录音共 19 个样本，K=15 共 285 个。后者每条首末编号差 26–241，中位数 117。缺少相应时间戳时无法声称“一秒多清水”。

## 优先做的验证与测试边界

**优先排除同录音类别记忆。** [录音元数据](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212/recordings.csv)中每条 Val 录音只有一种目标场景类别。[相机证据](../../../tools/baselines/da_cmold_models.py#L184)按帧汇总，再广播到声呐分类格点。正序 18 次录音切换有 15 次前后同类，三种置换分别为 5、8、3 次。正序相对三种置换平均高 +2.79 / +4.00 pp，置换均值仍比 Frozen 高 +6.03 / +10.56 pp。这是顺序敏感性的观察，尚未确定原因。

建议先在 Val 登记并比较一个简单对照，保持相同清水预算和取帧，冻结声呐，只缓存前段光学类别分布用于后段分类修正。再分别固定教师目标、损失权重和跳帧规则，每次只改变一项，记录相机修正、优化器步数和实际参数变化。逐录音报告得失及换类后的表现。以上均为建议，未运行。若缩小论文主张并继续，另记新协议及例外理由，保留原 A3、A4 失败。

- **Step C**　[历史登记](../../results-2026-12-29.md)中 Wave 2C、2D 已对 Test1449 记分。后续可称“冻结后的 Wave 6 在线协议首次记分”。[七条录音从旧 Train 转入新 Test](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212/README.md#L13)。若 clean-13 要隔离其在线状态影响，应从初始状态单独跑 13 条 Continual，预先固定顺序和重置方式。后 60% 的分数不能与历史全段直接比较。
- **读取边界**　[旧加载器](../../../tools/baselines/run_uxo_sonar_regime_shift.py#L79)先解析整个来源版 train、val COCO，再按当前 Val 取记录。这会把旧 Train 中已转入新 Test 的 564 对标注读入内存。[图像预载](../../../tools/analysis/eval_uxo_wave6a_ablations.py#L152)只选当前 Val，未发现用这些测试样本适应、记分或调参的证据。[判决文件中的两个 false](../../../tools/analysis/eval_uxo_wave6a_ablations.py#L1833)是固定写入值，无法证明文件访问隔离。后续宜用物理分离的 Val 清单与标注，并记录实际读入的 ID。
- **Step B**　RGBS50 三份 A0 权重可用。[原 2.5 小时估算](../../plans/uxo-sonar-regime-5090-master-plan-20261216.md#L34)对应 Wave 3 融合，未含完整在线验证。[冻结协议](../../plans/rgbs50-c2kd/README.md#L65)限定跟踪标注及序列分组，需要明确单端不可见帧、切流和评测规则。未连接 5090 或恢复传输。Step C 的 30 分钟估算同样未经实测。
