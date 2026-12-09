# R2 · 从预测独立复算四臂指标

你是复算人。只允许新建两个文件：`D:/tmp/kimi-r2/recompute.py`（脚本）和 `D:/agent_workspace/水下/声呐目标检测_workflow/experiment/archive/cmold-instance-aligned-kd-2077/dispatch/recompute-kimi.md`（报告）。不要修改任何已有文件，不要写其他路径。

python 用 `C:/Users/ASUS/AppData/Local/Programs/Python/Python312/python.exe`。它没有 pycocotools，请自己实现 COCO 风格的平均精度：每类按分数降序，IoU 阈值 .50:.55:...:.95 共 10 档，每档用 101 点插值（回收率 0、.01、…、1.00）计算 AP，再对 3 个类取平均。每个预测框只能匹配一个真值框，同分预测按输入顺序处理。

## 输入

- 真值：`D:/agent_workspace/水下/声呐目标检测_workflow/experiment/archive/cmold-instance-aligned-kd-2077/analysis/val725-ground-truth.json`。725 行，每行 image_id、category_id（1 起）、bbox（xywh）。
- 预测：同目录 `predictions/` 下的 `a-0.json` … `d-0.json` 共 11 个文件。每行 image_id、category_id（1 起）、bbox（xywh）、score。
- 已登记的读数：同目录 `local-readings.json`。每个模型的 mAP、AP50、AP75 与 coverage75 在里面。

## 要做

1. 对 11 个模型分别算 mAP@[.5:.95]、AP50、AP75，以及「同类 IoU ≥ .75 候选覆盖」（每张图是否有至少一个同类别预测框与真值框 IoU ≥ .75；统计有这种候选的图数，分母 725）。
2. 与 local-readings.json 逐项比较，列出每个模型的差值。
3. 先用一个你自己构造的小例子（3 张图、含一个同分和一个重复检测）检查匹配和插值是否正确，把小例子和结果写进报告。

## 报告格式

`recompute-kimi.md` 先给一张 11 行的表：模型、复算 mAP、登记 mAP、差值、复算 AP75、登记 AP75、差值、复算覆盖、登记覆盖。然后回答：是否有任何模型的 mAP 差值超过 0.05 点。最后写明脚本路径和运行命令。数值保留两位小数。

验收：11 个模型的 mAP 差值都小于 0.05 点，覆盖数完全一致。
