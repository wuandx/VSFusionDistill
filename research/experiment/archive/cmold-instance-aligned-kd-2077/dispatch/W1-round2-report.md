# W1 · 第二轮结果报告草稿

你是撰稿人。只允许新建一个文件：D:\agent_workspace\水下\声呐目标检测_workflow\experiment\archive\cmold-instance-aligned-kd-2077\analysis\round2-report-draft.md。不要修改任何已有文件。

## 要读的文件

1. D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\plans\\cmold-instance-aligned-kd-2077-round2.md（第二轮计划）
2. D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\archive\\cmold-instance-aligned-kd-2077\\analysis\\local-readings.json（已有读数）
3. D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\archive\\cmold-instance-aligned-kd-2077\\analysis\\seed0-decision.json（seed 0 的判定输出；若该文件不存在，说明 E-0 尚未完成，报告里写「E-0 未完成」并跳过相关段落）
4. D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\archive\\cmold-instance-aligned-kd-2077\\dispatch\\review-decision-deepseek.md 与 recompute-kimi.md（两份审查；不存在就跳过）

## 报告要求

读者是没有跟过这个实验的人。先说结论，再给证据。

- 开头三句：做了什么、D 和 E 的 seed 0 读数是多少、按计划第二节判定为哪一条。
- 一张表：A、C、D、E 各臂的 seed 数、mAP 均值与范围、AP75、IoU≥.75 候选覆盖。
- 一段说明 D、E 用的是同一个纯光学教师，区别只在教师看哪张相机图；两者都不是融合教师。
- 一段说明 85 张声光类别冲突样本在两臂各有一组，数量相同、样本不同。
- 一节「逐录音 mAP」，9 条录音 × 四臂（缺的格子写「—」）。
- 一节「还不能下的结论」，至少写三条。
- 数值只能来自上面列的文件，保留两位小数。不要写没有出处的数字。

## 更正与补充（第二次派发）

- `local-readings.json` 已更正：此前 E 的 seed 0 在 `pooled` 一栏误用了 0–1 的小数，现已统一为百分点。请以文件当前内容为准，不要沿用上一版草稿。
- `seed0-decision.json` 的规则编号以 `decide_instance.py` 为准：规则 2 是「D、E 都高于 A 且 |D−E| < 1.0」，规则 3 是「D 高于 A 且 D−E ≥ 1.0」。R1 审查文件是对旧版计划的意见，不定义规则编号。
- E 的 seed 0 已由独立实现复算，与登记值一致（见 `analysis/recompute-reference.py` 的输出）。报告里可以写「12 个模型全部复算一致」。
- 新增要读的文件：`D:\agent_workspace\水下\声呐目标检测_workflow\experiment\plans\cmold-instance-aligned-kd-2077.md`（第一轮冻结协议，含 A、C、D、E 的定义）。各臂定义以它为准。
