# 原生 YOLOX 的定位变化与 CMOLD 式（21）、（23）的单项作用

## 比较的是哪些量

训练集固定 2,091 对、25 条录音，开发集固定 725 对、9 条录音，来自 4 个登记来源。A 只有声呐监督；C 在同一硬损失上增加固定相机教师的 objectness 和类别蒸馏。原生 YOLOX 的 objectness BCE 总和除以正样本数，框项为 5 × (1 − IoU²)。只改式（21）时 BCE 除以全部格点数。只改式（23）时框项改为 1 − IoU，同时改变外层系数和 IoU 的幂。两式同时改另外单列。固定阈值、相机权重、初始化与同 seed 的样本及镜像顺序。终点一律取 200 轮、52,400 步的实际 raw 权重，在 Val725 上计算 pooled COCO mAP@[.5:.95]。[协议与四个单元](../../experiment/archive/cmold-single-loss/factorial/protocol.md) · [论文描述与作者未披露的条件](cmold-reproduction-gap.md)

论文未共享逐样本划分、训练头的可运行实现及确切的软损失整体权重等内容。下面的受控训练检验的是在本地固定实现中采用这两条书面公式的作用，分类目标等其余实现保留 YOLOX 的选择。

## 原生蒸馏为什么会少出准确框

旧 seed 0、第 200 轮，在 725 张开发图上，IoU≥.75 的正确类别候选由 537 个降至 532 个，二者都是每张命中图只有一个符合条件的框。逐图配对是 55 张失去、50 张新增。IoU≥.90 时是 176 对 149，59 张失去、32 张新增。逐级重放，.90 的任意类别原始解码框覆盖已经从 324 降至 283；NMS 反而将筛分后 55 张的差距缩到 27 张。固定全套类别和 objectness 评分，仅把解码框从 A 换成 C，mAP 两种换法都下降 0.93–0.95 点。固定框而只换 C 评分提高 0.59–0.60 点。这个历史运行中，可定位的框变差，评分抵消了其中一部分。单改中心或宽高的反事实存在明显交互。[逐帧及录音核验](../../experiment/archive/cmold-single-loss/paired-coverage/README.md) · [八种检测头互换](../../experiment/archive/cmold-single-loss/native-localization/README.md)

在同一学生检查点、同一优化器动量上另做一次更新，可以直接看到响应蒸馏如何影响框坐标。硬损失加零倍蒸馏时预测逐值相同；加入 objectness 或分类 KD 时，声呐 backbone 和 neck 的参数更新改变，单加 objectness 时回归塔更新也变。框输出卷积本身相对硬损失的参数差为零，72 张图的固定网格仍全部出现微小坐标位移，所有组都未触发梯度裁剪。在已蒸馏的 C 起点，三个批次的完整 KD 都让固定最佳网格的平均 IoU 略降；A 起点的方向随批次变化。该干预识别了一条真实的单步训练路径，未给出其对末轮差距的占比。[单步参数、预测及反例](../../experiment/archive/cmold-single-loss/one-step/README.md)

## 只改式（21）的中间轨迹

严格 seed 0 的原生与式（21）四臂，使用同一初始化与前缀访问、镜像顺序。表内为 200 轮日程的指定中间节点，以百分点表示 C−A。

| 轮次 | 原生 A | 原生 C | 原生 C−A | 式（21）A | 式（21）C | 式（21）C−A | 两种蒸馏收益之差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 59.7842% | 52.0463% | −7.7379 | 54.4373% | 1.7469% | −52.6904 | −44.9525 |
| 100 | 60.4642% | 54.2952% | −6.1690 | 58.9294% | 2.2226% | −56.7067 | −50.5378 |
| 200 | 62.9940% | 55.6493% | −7.3447 | 58.4840% | 2.5194% | −55.9646 | −48.6198 |

第 50/100 轮，式（21）C 的 2,091 次训练图像访问均形成蒸馏对。其验证预测仍在 456/463 张图里留有正确类别的 .75 准框，但只有 6/3 张把准框排在同类首位。保持原框及原分数集合，仅在每图真类别内重排，mAP 分别从 1.75% 到 19.33%、2.22% 到 23.03%。第 50 轮，每图真类前十中的 5,386 个完全图外框，全部从有效图像区域的网格解码出来。只在 NMS 前排除 padding 网格时 mAP 为 1.86%。仅从最终输出删去图外框，50/100 轮 mAP 分别恢复到 5.41%/11.71%。[50 轮原件](../../ARTIFACTS.md#workflow-local-artifacts) · [100 轮原件](../../ARTIFACTS.md#workflow-local-artifacts) · [网格来源与误差](../../experiment/archive/cmold-single-loss/grid-origin/README.md)

冻结这两个第 50 轮 C，在相同 96 个训练对上按实装规则重放。原生的 863 对师生框都命中各自的目标；改式（21）后的 865 对中，相机框均命中，声呐位置全部是 SimOTA 背景且解码框的 IoU<.10，尽管类别全部正确。保持这些声呐 logits、教师、分配标签与软损失不变，只将硬 objectness 分母由正格数改为全格数，473/865 个位置的合计导数由压低 objectness 翻为抬高，涉及 95/96 张图。这是给定输出的直接梯度方向。训练时网络参数在多个位置共享，不能由冻结重放倒推出某段历史中每次更新后的置信度，或给它分配一个最终 AP 百分比。[训练对与梯度证据](../../experiment/archive/cmold-single-loss/training-ranks/README.md) · [独立复算与下一问](../../experiment/archive/cmold-single-loss/independent-review.md)

## 两种子的正式终点

严格 seed 0 首四个终点已经独立复算。仅式（21）时，蒸馏模型第 200 轮仍有 479/725 张带同类 IoU≥.75 的框，其中 7 张同类首位就命中。固定已有框的同类理想 mAP 上界为 60.63%，只在每图真类别内重排为 22.37%。完全在图外的框占每图真类前十名的 5,590/5,894，全部由有效网格解码。屏蔽 padding 网格后 mAP 从 2.5194% 到 2.5230%，仅删除画面完全无交集的已有框则到 15.0889%。在相同 96 个训练对上，原生 C 的 863 对全部命中，式（21）C 的 865 对又全部把相机目标配到了声呐背景，固定 logits 改分母使 303 格的合计梯度翻为抬高。原生与式（21）的蒸馏增益差 −48.62 点在九次删除一条录音后均为负，范围 −51.70 到 −44.40 点。[正式末轮与逐节点成绩](../../experiment/archive/cmold-single-loss/factorial/results.json) · [固定候选重算](../../experiment/archive/cmold-single-loss/paired-coverage/factorial-accepted-ranks.json) · [原网格核对](../../experiment/archive/cmold-single-loss/grid-origin/accepted.json) · [录音与来源复算](../../experiment/archive/cmold-single-loss/recording-sensitivity/README.md)

原生 C 的机制还需按运行条件解释。严格 seed 0 的 CPU 交叉重放中，固定评分将 A 的框换为 C 仍降低约 0.66–0.74 点；固定框换 C 的评分却降低 6.62–6.70 点。旧非严格 seed 0 的后者提高约 0.59–0.60 点。评分改善仅在旧运行成立。CPU 原生重放各多一个预测，三项 AP 的最大误差为 0.0162 个百分点，尚待原 GPU 同网格重放。[严格条件的 CPU 核对](../../experiment/archive/cmold-single-loss/native-localization/strict-seed-0/cpu/verified.json)

在 seed 0 第 50 轮，原生、仅（21）、仅（23）、双改的 C−A 依次为 −7.74、−52.69、−9.33、−44.40 点，按四项计算的交互为 +9.87 点。双改 C 自身只有 2.2300% mAP，每图真类前十合计 6,477 个框，仅 145 个完全在图外，4,917 个完全在图内且与 GT 的 IoU<.10。因此排序失效可以由图内高分背景造成，之前在仅式（21）C 观察到的大量图外框无法解释所有公式条件。[同轮八组原始预测](../../ARTIFACTS.md#workflow-local-artifacts) · [独立审查记录](../../experiment/archive/cmold-single-loss/independent-review.md)

截至 12 月 2 日 13:27，正式末轮验收 4/16。剩余单元随同卡队列完成后继续按相同条件比较。[训练进度](../../experiment/archive/cmold-single-loss/factorial/progress.json) · [全部实验索引](../../experiment/archive/cmold-single-loss/README.md)
