# Q2 · 审查「质量加权蒸馏」实现（只读）

你是审查者。不要修改、新建或删除任何文件，只提交一份报告。报告用简明中文，先给总判定，再逐条列问题。

## 背景

本实验在声呐学生上做蒸馏。教师是纯光学相机模型，在相机真值框内、置信度 ≥ .10 的格点上给出响应；学生接收位置是声呐真值框的 SimOTA 正样本。每张图取 K 对（K = 两侧数量的较小者）。损失为：objectness 的 0.5×平方差均值，分类的 0.5×T²×KL（T=2），两者对图内 K 对取平均。

本轮新增「按对加权」：每对有一个权重 w，图内归一化到平均值 1，损失改为加权求和除以 K。两种权重：
- `conf`：教师在温度 1 下的最大类别概率。
- `conf_iou`：上面的值 × 教师格点框（中心 ± 半个 stride）与该图相机真值框的 IoU。

## 要读的文件（只读）

1. D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\archive\\cmold-2077-paper-alignment\\kd_instance.py
2. D:\\agent_workspace\\水下\\声呐目标检测_workflow\\experiment\\archive\\cmold-2077-paper-alignment\\verify_instance.py

## 请逐条回答

1. `signal_weights`、`pair_weights`、`instance_responses` 的公式是否与上面的描述一致？归一化是否按图进行？权重为 None 时是否与不加权完全等价？
2. 教师格点框与相机真值框的坐标约定是否一致（都是同一张 640×640 预处理画布上的像素坐标）？IoU 的计算有没有维度或顺序错误？
3. 权重是否被正确 detach？有没有把梯度传到教师或权重上？
4. `branch_responses` 里每张图的权重读数（min、max、mean、归一化前的 mean）是否与实际用于损失的权重一致？无配对的图是否读作全 1？
5. `after_train_epoch` 的清空是否完整？连续两轮的记录长度是否仍为 2,077？
6. verify_instance.py 的独立参考实现 `reference_weighted` 是否真的独立于被测代码（不复用 `signal_weights`、`pair_weights`、`instance_responses`）？它的断言是否足以发现权重错配、按批而不是按图归一化、忘记归一化这三类错误？
7. 有没有会导致训练结果不可信的其他问题？

## 报告格式

- 第一行：`总判定：通过 / 有条件通过 / 不通过`，后接一句理由。
- 然后按 1–7 逐条写「结论 + 证据（文件与行号）+ 若有问题，建议的最小修改」。
- 最后列出你没有核对到的内容。
- 不要提出范围之外的改进建议。
