# RGB YOLOX-M 历史权重核对

旧 Train2091 的 camera-only YOLOX-M 已训满 50 轮、13,100 步。逐条对比时，当前 Train2077 全部包含在旧训练集里，旧训练集多 14 张。两轮的 RGB Val725 完全相同。对共有的训练及验证图，图像 SHA-256、图尺寸、录音、框和类别一致。旧训练集与当前 Val725 在样本和录音层面均无交集。[逐项核对](evidence.json)

| 相机教师 | RGB 训练图 | 轮数 | Val725 mAP@[.5:.95] | AP50 | AP75 |
|---|---:|---:|---:|---:|---:|
| 旧 YOLOX-M | 2,091 | 50 | 83.13% | 99.38% | 98.58% |
| 本轮 YOLOX-S | 2,077 | 200 | 73.37% | 86.96% | 86.06% |

两份读数属于 RGB 教师，来自各自末轮 actual raw 的存档。在同一批 RGB 标注上的差值同时包含教师型号、训练成员和预算变化。[旧 M 末轮指标](../../../../runs/sonar-teacher-cmold-2655/ap50-followup/flyby/teacher-monitor/camera-epoch50.json) · [本轮 S 末轮指标](../evidence/camera/complete.json)

5090 上的旧 M 末轮权重 SHA-256 与完训存档一致。把它临时加载到现有 polar2 的固定批次验证器，以同一学生起点和既有八对输入独立复算。72 对候选通过，五项训练损失及总损失的最大梯度绝对误差为 3.73×10⁻⁹。完成的是白盒预检，未执行优化器更新。已选定 M 为下一份 polar2 C 的候选教师。[预检指纹](evidence.json) · [独立换教师对照协议](protocol.md)
