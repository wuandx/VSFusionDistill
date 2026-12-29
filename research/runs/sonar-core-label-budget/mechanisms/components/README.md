# Core210 的分类与 objectness 蒸馏对照

本目录的 `cls-only` 保留 CMOLD 分类 KL 项，`obj-only` 保留 objectness 概率均方差项，各自沿用完整 C 臂中的系数。对应的另一个响应仍计算前向值供核对，随后与计算图分离，并从优化目标移除。声呐原生 YOLOX 检测损失在每个条件下均开启。与同种子的母实验 A、C 合并后可比较四种开关组合。[预登记](../../../../experiment/plans/sonar-budget-mechanisms.md) · [总体结果与解释](../README.md)

[训练入口](run.py) 直接调用母实验的 `stage2.run`。在母实验使用的 WSL Python 环境中，例如运行 `python -B run.py cls 0` 可执行 seed 0 的仅分类臂；已有末态会复验指纹。每种配置的 `inputs/` 和 `shared/` 指向母实验冻结输入，新的输出各自保存在 `{cls-only,obj-only}/seed-{0,1,2}/budget-210/c/`。末层目录名 `c` 对应母训练器的教师分支。

每个末态目录保存原始学生权重、全部 Val725 预测和实际验证 ID。`gradient-audit.json` 记录首批与原 A/C 的硬损失及原 C 两项光学前向值核对，也记录当前光学损失分别对分类和 objectness 输出卷积的梯度范数。其中 `enabled_unscaled`、`excluded_unscaled` 都包含原 CMOLD 系数，拆分时保留该数值。`component-verified.json` 仅在 550 步和 725 张均验收后生成，记录与原臂匹配的初始权重、训练访问和掩码等指纹。完整区间及交互按九条验证录音的配对重采样报告。[评分入口](../score_experiments.py)
