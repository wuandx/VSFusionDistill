# Q1 · 给实例对齐蒸馏加上每对信号的权重

只允许修改两个文件：

- `D:\agent_workspace\水下\声呐目标检测_workflow\experiment\archive\cmold-2077-paper-alignment\kd_instance.py`
- `D:\agent_workspace\水下\声呐目标检测_workflow\experiment\archive\cmold-2077-paper-alignment\verify_instance.py`

不要新建文件，不要修改其他文件。

## 现状

`kd_instance.py` 里的 `instance_responses(student, teacher, camera_boxes, positives)` 对一张图的若干对信号（教师格点 → 学生格点）计算两项损失并取平均：objectness 的 `.5 * (sigmoid(s) - sigmoid(t))^2`，分类的 `.5 * T^2 * KL(softmax(t/T) || softmax(s/T))`，T = 2。目前每对信号的权重都是 1。

## 要做的改动

### 1. `instance_responses` 增加可选参数 `weights`

签名改为 `instance_responses(student, teacher, camera_boxes, positives, weights=None)`。

- `weights` 为 `None` 时，结果必须与现在**逐位相同**（不要改写现有计算顺序）。
- `weights` 是与 `positives` 对齐的列表：`weights[image]` 是长度等于 `positives[image]` 的一维张量，对应学生正样本的顺序（即 `positives[image]` 里每个格点的权重）。配对时只用到前 k 个正样本，所以只用 `weights[image][:k]`。
- 加权时每张图内部先归一化：`w = w * (k / w.sum())`，k 为该图的配对数（`w.sum()` 为 0 时不做归一化并抛异常）。之后把原来对 k 对取平均改成对 k 对取加权和除以 k，即 `sum(w_i * loss_i) / k`。这样一张图的损失量级与不加权时相当。
- `k == 0` 的图仍记 0。
- 返回字典增加一项 `kd/weight_mean`，值为本批所有图归一化后权重的均值（`weights is None` 时不增加这一项）。

### 2. 新增一个权重计算函数

```python
def signal_weights(teacher, pairs, mode):
    """Per-pair weights before per-image normalisation.

    mode 'conf': the teacher's maximum class probability at temperature 1 on its own cell.
    mode 'conf_iou': that probability times the IoU between the cell's decoded box and
    the image's camera ground-truth box (the first box of that image).
    Returns a list aligned with ``pairs``: for image i a 1-D tensor of length
    ``pairs[i]['student_candidates']``; the first k entries belong to the pairs, the rest are 1.
    """
```

Decode 框的写法照 `mmdet/models/dense_heads/yolox_head.py` 里 `distance2bbox` 的用法：中心加减步长的一半，`priors` 的后两列是步长（可从 `teacher` 元组的第 4 项取，`flatten_rank_inputs` 返回的 priors 形状为 [8400, 4]，前两列是中心，后两列是步长）。IoU 用 `mmdet.structures.bboxes.bbox_overlaps` 计算。

### 3. `InstanceAlignedKD` 增加 `mode` 参数

`__init__(self, teacher, out, mode=None)`：`mode` 取 `None`、`'conf'` 或 `'conf_iou'`，其他值抛 `ValueError`。`branch_responses` 里按 `mode` 计算权重并传给 `instance_responses`。

### 4. 每轮记录增加权重读数

`after_train_epoch` 写入 `kd-instance.jsonl` 的记录里增加 `weight_mean`（整轮归一化后权重的均值）；`kd-instance-per-image.jsonl` 每行增加 `weight_min` 与 `weight_max`（该图归一化后权重）。`mode is None` 时写 1.0。

### 5. 验证器 `verify_instance.py`

在现有固定批次核验之后增加三项，任一不过就抛 `AssertionError`：

1. `weights=None` 时新的 `instance_responses` 输出与改动前的数值一致（把改动前 D 臂的固定批次读数写成常量放进脚本：`loss_obj` 8.843850082485005e-06、`loss_cls` 3.5533390045166016）。
2. 对 `mode='conf'` 与 `mode='conf_iou'`，用脚本里独立写的参考计算（不调用 `signal_weights` 与加权 `instance_responses`）复算固定批次的 `kd/loss_cls` 与 `kd/loss_obj`，误差小于 1e-6。
3. 权重全设为 1 时，加权结果与不加权结果误差小于 1e-9。

参考计算需要的量（教师格点、学生格点、相机框、priors）从固定批次的前向里自己取，不要调用被测函数。

## 完成标准

- 两个文件都能通过 `python -c "import ast; ast.parse(open(path).read())"`。
- `verify_instance.py` 在 WSL 的 GPU 环境里跑通，并重新写出 `fixed-batch-instance.json`，其中增加 `weighted` 一节记录两种 mode 的损失与配对数。
- 不要修改 `run_instance.py`，臂名由别人加。

## 报告

在最后输出：改了哪几处（行号）、三项验证的实测数值、以及你没把握的地方。
