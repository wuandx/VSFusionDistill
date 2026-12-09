# Q0 · 质量加权不训练回放

只允许新建一个文件：`D:\tmp\quality-replay\replay.py`。不要修改任何已有文件。

## 背景

蒸馏时，相机教师在相机真值框内的格点上给出类别概率，学生在一个声呐格点上接收。每一对（教师格点 → 学生格点）叫一对信号。我们要知道：如果按教师信号自身的可靠程度给每对信号加权，训练信号会有多大变化。

## 输入

目录 `D:\tmp\quality-replay\inputs\`：

- `teacher-grid.npz`：`obj`（N×8400，objectness logits）、`cls`（N×8400×3，类别 logits）、`valid`（N×8400，布尔，格点是否落在图像有效区内）。
- `pairs.npz`：`image`（P，）、`teacher_cell`（P，）、`student_cell`（P，）、`student_obj`（P，学生 objectness 概率）。
- `student.npz`：`obj`（N×8400）、`cls`（N×8400×3）。
- `images.json`：长度 N 的列表，每项 `{"sample_id": ..., "camera_label": 0|1|2, "sonar_label": 0|1|2}`。

N = 2,077，P 约为一万多对。坐标全部是展平后的格点编号。

## 要算的量

对每一对信号：

1. `teacher_conf`：教师在教师格点上、温度 1 的最大类别概率。
2. `teacher_class`：教师在教师格点上的 argmax 类别。
3. `teacher_class_correct`：`teacher_class` 等于该图 `camera_label`。
4. `kl2`：温度 2 的分类蒸馏损失，公式 `.5 * 4 * KL(softmax(teacher/2) || softmax(student/2))`，即 `F.kl_div(log_softmax(student/2), softmax(teacher/2), reduction='sum')` 对 3 个类别求和，再乘 2。注意方向：学生的 log 概率在前。
5. `obj_mse`：`.5 * (sigmoid(student_obj) - sigmoid(teacher_obj)) ** 2`。

然后按下面两种方式给每对信号一个权重，并**在每张图内把权重归一化到平均值 1**（每张图的权重之和等于该图的信号对数；该图没有对时不处理）：

- `w_conf`：等于 `teacher_conf`。
- `w_conf_iou`：等于 `teacher_conf * cell_iou`，其中 `cell_iou` 是教师格点 Decode 出的框与该图相机真值框的 IoU。格点的 Decode 框由格点中心与步长决定，**输入里没有给出中心与步长**，所以这一项请写成函数，参数从 `images.json` 同目录的 `grid.npz` 读取（键 `centers` N×8400×2 不存在时返回 None）；若读不到就跳过 `w_conf_iou`，并在报告里说明。

## 要输出的表

输出写到 `D:\tmp\quality-replay\replay-out.json`，并把同样的内容打印到标准输出：

- 每张图的信号对数：总数、均值、中位数、为零的图数。
- 按 `teacher_class_correct` 分组：对数、占比、`kl2` 之和、`kl2` 占比、`obj_mse` 之和与占比。
- 按 `teacher_conf` 四分位分组：同样的统计。
- 两种权重下，加权后 `kl2` 总和相对不加权的变化百分比；加权后各组（类别对/错、四分位）的 `kl2` 占比。
- 单独列出 `camera_label != sonar_label` 的那些图的信号对，重复上面的分组统计。
- 全部数值保留四位小数。

## 完成标准

- 脚本只依赖 numpy。读入后先断言 `obj.shape[0] == cls.shape[0] == valid.shape[0] == N`，`image` 的取值都在 0 到 N-1 之间。
- 用一小段写在脚本里的自造数据（3 张图、6 对）验证归一化：每张图的权重之和必须等于该图的对数，误差小于 1e-9；自检不过就抛异常。
- 报告（`D:\tmp\quality-replay\report.md`）：先写你实际算出的数字，再写一段不超过 150 字的说明：加权主要改变了哪一部分信号。不要给训练建议。
