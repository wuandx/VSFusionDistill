# Core210 与 Core86 的纯声呐 YOLOX-S 对照

另见[两份末步权重在同一批 1,881 张训练图上的扩标及 82 张盲审](pseudo-audit/README.md)。

2026-12-05。固定同一 RTX 5060、相同初始权重、seed 0、640 原生矩形图、无增广和 550 次更新，用末步 actual raw 在完整 Val725 原框上独立重算 pooled COCOeval。Core210 保留原来的 86 个框和类标，另加入 124 张 agent 复核声呐图，三类各 70 张。新增图中 44 张改框、31 张在容差内保留原框、49 张因边界不确定沿用原框。[冻结协议](../../../plans/sonar-core210.md) · [核心标注和逐帧记录](../../../../DataSet/reviews/sonar-human-pseudo-kd/core210/README.md)

| 训练核心 | AP50 | AP75 | mAP@[.5:.95] |
|---|---:|---:|---:|
| Core86，同卡重跑 | 69.20% | 12.64% | 25.65% |
| Core210 | 83.28% | 26.75% | 36.10% |
| 变化，百分点 | +14.08 | +14.12 | +10.45 |
| 历史 Core86，RTX 5060 Ti | 57.39% | 3.33% | 17.74% |

三类 AP50 变化按炸弹、迫击炮、燃烧弹顺序分别为 +1.20、+31.10、+9.93 个百分点。主比较为同卡重跑的 86 和 210 两臂。历史 86 张的预测用同一程序复算，三个指标最大绝对误差为零。历史训练的设备和初始状态指纹有差别。结果适用于这一批核心标注和 seed 0。[独立复算及两组原始指标](results.json)

### 验收证据

- Core86 为 50 轮，Core210 为 20 轮再加 10 个批次。逐图核对实际 loader 的框、类标及成员。两组首批前权重指纹都为 `90819197…ecd2`，从配置中扣除训练清单和轮次派生字段后内容逐项相同。已核对末步 raw 与现场模型逐 tensor 相等。冻结验证框 SHA-256 为 `9c9e0dad…1b7`，两组各走完 725 张，验证样本顺序一致。[Core86 配置与指纹](evidence/core86/complete.json) · [Core210 配置与指纹](evidence/core210/complete.json)
- 原 5060 Ti 工位 SSH 认证失败后改在当前 5060 上成对运行。训练沿用 PyTorch 2.7.1+cu128、MMEngine 0.10.7、MMDetection 3.3.0。当前主机使用 MMCV 2.1.0 lite 与原 CPU NMS 运算规则的等价实现，训练两组共用该环境。CPU NMS 对照 torchvision 通过 320 个随机用例和空输入检查。Core86 第一次尝试在模型包装时因兼容模块的导入元信息不足退出，修复后在独立尝试中完成全 550 步。[NMS 实现](cpu_nms.py) · [失败记录](../../../../ARTIFACTS.md#workflow-local-artifacts) · [Core86 日志](../../../../ARTIFACTS.md#workflow-local-artifacts) · [Core210 日志](../../../../ARTIFACTS.md#workflow-local-artifacts)
- 已发布两份末步 actual raw 权重、Val725 后处理预测和训练访问清单。到此完成 210 张对照，420 张留待决定。[Core86 权重](../../../../ARTIFACTS.md#workflow-local-artifacts) · [Core210 权重](../../../../ARTIFACTS.md#workflow-local-artifacts) · [复算入口](score.py)
