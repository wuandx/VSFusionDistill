# DA-CMOLD 阶段 2.7 已完成模型的 Test885 一次记分

- **立项日期**：2026-12-10
- **依据**：2026-12-07 用户「只看完成模型的分数」（见 [cmold-2077-test885-score.md](cmold-2077-test885-score.md) 与 AGENTS.md 第 7 条），以及 2026-12-10 用户批准进入分支 B。
- **性质**：只推理、不训练、不改权重、不改任何已冻结产物。分数只登记，不用于选方法、不用于决定是否继续训练、不据此调参。方法比较与去留仍按 Val885。

## 对象

阶段 2.7 口径（6:2:2 `Train2655 / Val885`）下已写 `status.json` 的完成模型，每个种子两个臂：

| 臂 | 权重 | 说明 |
|---|---|---|
| `B0` | `runs/da-cmold-phase1/b0-sonar/raw_epoch_50.pth`（seed 0）、`runs/da-cmold-phase25/seed-{1,2}/b0-sonar/raw_epoch_50.pth` | 纯声呐单流无蒸馏基线，50 轮、16,600 步 |
| `DA-CMOLD-Lite`（`b0-gatecls`） | `runs/da-cmold-phase27/seed-{s}/b0-gatecls/raw_epoch_20.pth` | 全冻结 `B0(s)` + 冻结 `Bcam-deg` + `DQE-v2` + `BayesianLogOddsGate`，20 轮、6,640 步 |

`B0` 入选的理由：它是 `DA-CMOLD-Lite` 的冻结底盘，没有它的测试集读数就无法解释融合臂的差值。两者都在同一批 885 张图上各推理一次。

**不入选的臂**：五组手工规则臂（`Rule-Fixed / Rule-Fixed-a060 / Rule-Hard / Rule-IQM / Rule-DCP`）是 `B0` 预测与相机 top-1 的零训练后处理，在测试集上记分需要额外的相机测试推理；本次不做，记为边界。

## 测试集

`DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/` 的 Test885：885 张图、885 个框、13 条录音。

- `freeze.json` 的 sha256 `a5c24647…b439476`，与 2026-11-29 的 Test885 冻结记录 `source_freeze_sha256` 一致。
- `sonar_test_coco.json` 的 sha256 `52e3c4b4…4cca97`，与该冻结记录的 `coco_sha256` 一致。
- `camera_test_coco.json` 的 sha256 `2da914e6…720bec`、`test.txt` 的 sha256 `402f3a74…ad64b5c`（后者与该冻结记录的 `members_sha256` 一致），均按 `freeze.json` 的 `manifest_sha256` 逐文件复核。
- 计数与 `freeze.json` 的 `roles.test` 一致：885 对、13 条录音、三类 343 / 297 / 245。
- 与训练和选型数据互斥：样本交集 0、录音交集 0（train 32 条、val 11 条、test 13 条）。

**标注口径。** Test885 与 Train2655／Val885 同属 6:2:2 原标注（`frozen_5840` / `assistant_visual_box` / `new_dual_visual_review`，测试集另有 8 张 `existing_dual_visual_review`），不是 2,077 口径的重建标注。因此本次读数不能与 [cmold-2077-test885-score.md](cmold-2077-test885-score.md) 的 2,077 口径分数相减。

## 唯一改动与对照

- **唯一改动**：无。只在测试集上做一次推理，评测设置沿用训练时的设置（640 letterbox、`rescale=True`、batch 16、`shuffle=False`、score 0.01、NMS 0.65、每图最多 100 框）。
- **对照**：同一 seed 的 `B0` 与 `DA-CMOLD-Lite`，同一批 885 张图、同一评测函数。
- **档位**：只在 `d0`（真实清水相机帧）上评。7 档合成退化与 3 档 OOD 不在测试集上做，因为冻结协议要求每张测试图只推理一次。

## 做法

脚本 `tools/baselines/score_da_cmold_phase27_test885.py --seed {0,1,2}`。

1. **前置核验**（任一失败即停止，不记分）：`freeze.json` 与 manifest 哈希；计数、录音数、类别分布；train／val／test 样本与录音互斥；885 张声呐图与 885 张相机图文件存在；权重哈希与各自 `status.json` 一致（`B0`、`Bcam-deg`、`Lite`）；`Lite` 保存的声呐子权重与 `B0` 逐 tensor 相等；本 seed 的 `test885/` 目录不存在。
2. **身份核验**：先在 Val885 `d0` 上用同一推理函数复跑，与登记读数逐项比较——`B0` 对 `status.json` 的 `val_history["50"]["d0"]`，`Lite` 对 `status.json` 的 `final_val885.levels.d0`（含 `gate_mean`）。容差 `1e-3`，与 [sonar-students-2655-test885.md](sonar-students-2655-test885.md) 的 0.1 个百分点一致。这一步证明加载的确实是登记过的那个模型。
3. **测试集推理一次**：`B0` 走 phase 1 原函数 `evaluate_single_stream`；`Lite` 走与 `evaluate_lite_levels` 相同的数据集、批大小与推理循环。
4. **记录**：pooled（`mAP@[.5:.95]`、`AP50`、`AP75`、`APsmall/medium/large`、`AR@1/10/100`）、逐类、逐录音（13 条）、`Lite` 的 `g_eff` 均值／标准差与激活帧数。
5. **输出**：`runs/da-cmold-phase27/seed-{s}/test885/{b0,lite}/`（`predictions.json`、`metrics.json`）与 `completion.json`。全部断言通过后才创建目录；目录已存在时脚本直接拒绝，**测试分数只记一次，不重算、不覆盖**。

## 判定与停止

没有判定标准，因为不做选择。停止条件：manifest 或权重哈希不符、计数或互斥核对失败、Val885 复跑对不上、预测出现非有限值或越界类别、输出目录已存在。

## 已知边界

- 只在 `d0` 评；退化档与 OOD 档的测试集表现未知。
- 五组手工规则臂没有测试集读数。
- Test885 是同场次录音留出，部分录音共享 GoPro 母片。
- 2026-11-29 的 T／A／B／C Test885 读数（50 轮、Train2655 口径，49.84 / 50.11 / 50.72 / 50.28 mAP）是另一批模型，只能作背景参考，不能与本次读数相减。
