# Train2077 polar2 seed 0 使用 RGB YOLOX-M

目的为检验更换已训练的 RGB 教师后，声呐学生的 Val725 指标如何变化。本次先核对旧教师的数据、权重与现有训练代码的兼容性。新的正式学生运行单独登记。

拟比较既有同卡 polar2 seed 0 的 `A`、`C-S` 与新 `C-M`。新 C 唯一配置变更为 RGB 教师切换为旧 Train2091 camera-only YOLOX-M 的第 50 轮 actual raw 及对应模型配置。RGB 教师训练集中多出 14 张同训练录音的图，且训练预算不同，比较衡量整份教师替换的效果。严控型号因素时另训同 Train2077、同 200 轮配方的 RGB M。

固定 5090、Train2077、Val725 polar2 原图框、学生初始化、seed 0、样本和镜像顺序、200 轮、batch 8、硬软损失、阈值与后处理。A 无教师计算，直接引用已验收的同卡同 seed 末轮。开训前需核对旧教师 SHA-256 与类别顺序，并用当前 polar2 的既有 8 对固定批次核对五项损失及梯度。

以第 200 轮 actual raw 的完整 Val725 pooled COCOeval 为判定，独立复算 mAP@[.5:.95]、AP50、AP75。分别列 C-M 对 C-S 和对 A 的百分点差，单 seed 结果用于本配方的探索。任一输入、数值、训练顺序或验证成员核对失败时停止对应阶段，达到有效末轮和独立复算后结束。本实验范围为冻结 Train/Val。

[既有 polar2 端点及协议](../polar2-seed0-5090/README.md) · [旧 M 完成记录](../../../../runs/sonar-teacher-cmold-2655/ap50-followup/flyby/teacher-monitor/camera-final-status.json)
