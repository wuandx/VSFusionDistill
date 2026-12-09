# CMOLD 表 5 的蒸馏增益为何难以复现

## 2026-12-03 · 对回逐帧浏览页的两个种子

**最接近浏览页现象的解释是，蒸馏改变了候选框和分数，但保留下来的候选框不够准。** 这个解释可以定量检验。固定 Train2655 同 seed 镜像训练的第 50 轮 actual raw，在浏览页默认的 Val725（9 条录音）上，逐张用真值从 C 的所有后处理框中选 IoU 最高的一个，允许纠正类别、删除其余框、按 IoU 理想排序。每图恰有一个 GT，所以上述分数给出固定框坐标、允许改类别条件下的 mAP 上界。原始四组的 mAP、AP50、AP75 和旧的仅换序对照均与存档以小于 1e−9 的误差对回。[逐阈值、理想选框、逐录音剔除](../../experiment/archive/cmold-reproduction-gap/training/viewer-candidate-gap.json) · [复算实现](../../experiment/archive/cmold-reproduction-gap/training/viewer_candidate_gap.py)

| Train2655 镜像 / Val725 | A 实际 mAP | C 实际 mAP | C−A | C 的固定框上界 | A 加论文增幅的目标 | 上界到目标仍差 |
|---|---:|---:|---:|---:|---:|---:|
| seed 0 | 64.01% | 63.82% | −0.19 点 | 68.88% | 77.61% | 8.73 点 |
| seed 1 | 58.66% | 64.97% | +6.31 点 | 70.10% | 72.26% | 2.16 点 |

seed 0 的 AP75 提高 2.31 点，AP80、85、90、95 全部下降。seed 1 的四项则分别提高 10.05、12.33、6.59、0.89 点。两个 C 的实际 mAP 只差 1.15 点，两个 A 差 5.36 点；不同初始种子下基线强弱占了两次增益差的很大一部分。每次去掉一条 Val 录音再重算 pooled mAP，seed 0 的 C−A 为 −3.39 至 +3.37 点，最敏感的是 101416、101622。seed 1 的九次 C−A 均为正，范围 +4.84 至 +8.82 点。逐录音剔除度量本批样本的敏感性，跨来源重复性仍未知。

**沿训练链核对。**

1. **数据与标签。** 本地 4,425 对的清单、双端 ID 和框结构核对通过，开发范围的 6,080 张图与冻结指纹相符。四个来源组跨 Train/Val/Test，Val 没有 flyby，部分框来自目视标注，精确同步误差未知。论文用人工与模型伪标签，未公布对应本地样本的身份、最终框或可执行评估配置。标签边界和场景构成足以影响高 IoU 评估；这些证据仍不能量化它们解释了多少篇间差距。[数据核查](../../DataSet/reviews/uxo-4425-pair-review/README.md) · [论文 PDF 摘录](../../ARTIFACTS.md#workflow-local-artifacts)
2. **教师与蒸馏输入。** 在 A 缺少同类 IoU≥.50 框的开发小框子集，相机教师在其自身平面上分别命中 12/12、21/21 张，而 C 在声呐端补回 3/12、6/21 张。教师能辨认目标，只能说明信号可用。本地按各自 objectness 排名配对，传存在概率及类别分布，声呐框的直接坐标监督仍来自声呐 GT。相机框画得准也不直接提供声呐框应向哪条边移动。[教师逐样本记录](../../runs/sonar-teacher-cmold-2655/ap50-followup/scale/teacher-availability.json) · [蒸馏实现](../../tools/baselines/rank_kd_runtime.py)
3. **更新与候选生成。** 在同检查点、同动量仅加入 KD 的单步对照中，框输出卷积参数更新与硬损失对照一致，共享特征的变化仍引起了网格解码框的位移。YOLOX 的 SimOTA 正样本选择也对分数敏感。两个通道都能让响应蒸馏影响定位，长期影响的大小和正负方向仍待分离。另一个 Train2091 / Val725 的历史原生 200 轮实验里，.90 的任意类原始解码框覆盖已从 A 的 324 张降至 C 的 283 张，部分定位损失发生在 NMS 之前。[单步干预](../../experiment/archive/cmold-single-loss/one-step/README.md) · [原始检测头与 NMS](../../experiment/archive/cmold-single-loss/native-localization/README.md)
4. **分数和优化目标。** 同一套 Train2091 / Val725 严格训练，原生的 200 轮 C−A 为 −7.34 / +0.83 点。严格 seed 0 原 GPU 的逐框结果已和正式预测逐值对回。固定框替换 C 的评分使 mAP 降 6.63–6.69 点；固定评分替换 C 的框使 mAP 降 0.66–0.72 点。旧非严格 seed 0 的评分反而提高约 0.6 点。严格 seed 0 的主要降幅在评分，不能推广到浏览页的两次 50 轮训练。进一步只把 objectness 监督分母换成式（21）的全部网格，两 seed 的 A→C 分别为 58.48%→2.52%、40.58%→3.14%。这是另一种严重的背景排序失败，须和普通原生 C 分开。[原 GPU 交换实验](../../experiment/archive/cmold-single-loss/native-localization/strict-seed-0/cuda/verified.json) · [正式终点](../../experiment/archive/cmold-single-loss/factorial/results.json)
5. **对应论文的指标。** 表 5 从 A 到 C，AP50 只增 0.6 点，AP75 增 6.4 点，mAP 增 13.6 点。若按十个阈值等权，除 .50、.75 外其余八个阈值平均须增约 16.1 点，各阈值的原论文值未知。论文 AR@100 增 13.9 点；作者 C 在上限 10→100 时 AR 又增 4.1 点，浏览页两份 C 的 AR@10 与 AR@100 各自相同。作者表 6 的 objectness-only 为 79.4%，相对 A 已增 13.3 点；本地 Val885 同增强两 seed 的 objectness-only 增 1.04 / 3.86 点、AP75 增 5.51 / 11.12 点，AP90 均下降。两边都有存在性蒸馏改善检测的迹象，改善幅度、精细定位与候选分布明显不同。作者逐帧预测、伪标签、训练与评估成员仍是定位原论文大幅提升来源最有区分力的缺失证据。[论文表 5](../../ARTIFACTS.md#workflow-local-artifacts) · [表 6 正文](../../ARTIFACTS.md#workflow-local-artifacts) · [本地分支消融](../../runs/sonar-teacher-cmold-2655/kd-mechanisms/README.md)

本次只复算开发存档。从本地正式汇总读取到 14/16 个 200 轮终点，原生与仅式（21）均已具备两个 seed。以下历史段落保留当时的验收状态。

## 200 轮终点与可定位的原因

2026-12-02 完成。同一个 Train2091 / Val725、同一个 seed 和学生初始化，纯声呐 A 与相机蒸馏 C 均按事前约定评价末轮原始权重。四个 200 轮模型各更新 52,400 步。论文行使用作者自己的评估集，其成员未公开。

| 对照 | 纯声呐 A mAP | 蒸馏 C mAP | C−A |
|---|---:|---:|---:|
| CMOLD 表 5 | 66.10% | 79.70% | +13.60 点 |
| 本地原生 YOLOX，原 50 轮 | 60.36% | 59.53% | −0.83 点 |
| 本地原生 YOLOX，200 轮 | 58.35% | 58.00% | −0.35 点 |
| 本地按论文式 (21)/(23) 改写，200 轮 | 42.10% | 7.49% | −34.61 点 |

**原生 YOLOX 的瓶颈在候选。** 第 200 轮，A 在 537 张验证图上至少有一个类别正确且 IoU≥.75 的框，C 只有 532 张。对 C 的已有后处理候选使用真值选框、删除误检并理想排序，mAP 上界为 **64.19%**。要在本地 A 上复现 +13.6 点，需到 **71.95%**，还缺 **7.76 点**。只靠重排这批框无法得到论文增益。逐次去掉九条录音中的一条，C−A 为 −1.42 到 +0.63 点。

**纸面双改的瓶颈还包括置信度排序。** 725 张中有 671 张能找到同类 IoU≥.50 的框，只有 210 张把这种框排在该类第一。冻结所有框、类别和每图每类的原分数集合，使用真值在图内重新分配已有分数，C 的 mAP 从 **7.49% 升到 23.20%**。理想选框的上界为 58.38%。逐条去掉一条录音，双改 C−A 九次均负，范围 −39.00 至 −29.42 点。实际训练日志中 418,200 次样本访问有 417,960 次形成配对。具体配对是否定位到声呐目标，须看两端各自的框和真值。

使用独立编写的逐类 101 点 AP 评估器复算了四组终点及录音剔除，和 pycocotools 的 mAP、AP50、AP75 最大绝对差为 2.23×10⁻¹⁶ 以内。相机、表示、阈值与标签的测得影响和未知项分别列于下文。这四个长程模型只有 seed 0。[训练与候选核验全表](../../experiment/archive/cmold-reproduction-gap/training/README.md) · [原始预测与成员](../../ARTIFACTS.md#workflow-local-artifacts)

## 对照目标与当前判断

最终在预先冻结的 96 个训练对复验，原生 C 的 **864/864** 个配对在两端同时命中目标；纸面双改 C 的教师 **865/865** 命中，学生仅 **45/865** 命中。另有 **718 个**学生框与真值 IoU<.10，且被实际 SimOTA 分派为背景。固定末轮网络、教师响应和位置，只替换式 (21) 的分母，其中 **398 个**位置的 objectness 总导数由压低置信度翻为抬高置信度，反向翻转为 0。第 50 轮独立探针相应为 400/742。这里量出的是固定输出上的梯度方向，整网更新共享参数；仍不能把末轮的 −34.61 点全部分配给单一公式。[末轮逐位置复验](../../experiment/archive/cmold-reproduction-gap/training/objectness-gradient-200.json) · [双端框定位记录](../../experiment/archive/cmold-reproduction-gap/training/rank-localization-200.json)

CMOLD 表 5 的纯声呐 A 到完整 C，mAP@[.5:.95] 为 66.1% → 79.7%（+13.6 个百分点），AP50 为 94.3% → 94.9%（+0.6），AP75 为 76.4% → 82.8%（+6.4）。若采用同一组三类和十个 IoU 阈值等权平均，其余八个阈值的增益平均约为 **16.13 点**。复现目标是同一协议下的 C−A。[CMOLD 原页](../../ARTIFACTS.md#workflow-local-artifacts)

还有一个独立的已发表对照。CMHD 作者在 UXO† 的投影框上重做 CMOLD，用 YOLOX-S-Ghost 同构师生、640 输入和 50 轮。表 6 的同架构无蒸馏为 77.0%，其 CMOLD 为 75.3%（**−1.7 点**），另一个方法 CMHD 为 79.6%（**+2.6 点**）。同是公开论文，换一套实现和数据后，原 CMOLD 的 +13.6 已经没有复现。这项证据不能反推哪一个改动单独导致差别。[CMHD 正式 XML §4.3、表 6](../../ARTIFACTS.md#workflow-local-artifacts) · [期刊发表版](https://doi.org/10.3390/s26144340)

本地 C 的逐图 objectness 排序、两端取较小 K、概率 MSE、温度 2 的类别 KL 和两分支各 0.5 已由实际部署代码与梯度核验。SGD、batch 8、动量、衰减及学习率起止值也有论文依据。表中列出可以核实的实现差异，以及作者未披露的条件。

| 项目 | 可确定的差异或缺口 | 如何检验 |
|---|---|---|
| 师生模型 | 本地跨模态 C 为相机 YOLOX-M → 声呐 YOLOX-S。CMOLD §III-C 写师生共用 YOLOX 架构和输入分辨率，未明确跨模态的 S/M/L。论文另列的 M→S 仅用于声呐同模态对照。 | 逐项核对两份已解析配置。既有相机 S/M 的 200 轮录音留出对照，M 的 mAP 高 2.79 点，两者 COCO 预训练来源也不同；该差值只用于描述此相机对照。[原始权重与配置审计](../camera-baseline/per-class-baseline-results.md) |
| 优化目标与时间 | YOLOX 实装用正样本数归一化 objectness 和 5×(1−IoU²) 框项；纸面为全部位置与 1−IoU。现行多数 50 轮，论文表 2 为 200 轮。 | 同批精确梯度；同初始化、采样、相机教师重训 A/C。 |
| 声呐图和框 | 本地声呐用 beam×range 原生矩阵和人工审核的可见回波框。论文图 4、8、10 可见扇形；作者写明用少量人工标注的初始检测器给其余数据打伪标签。 | 相同原帧按官方 polar2 几何重绘，单独做换图推理和成对训练。论文图不能确定每一张训练图的渲染设置。 |
| 候选及评估 | 论文 C 的 AR@100−AR@10 为 4.1 点；多个本地 A/C 的这个量为 0。 | 同权重、同检测头输出，交叉改变 score、NMS 和每格类别数。 |
| 未披露项 | 约 4,700 对指训练加验证。未取得作者实际成员表、最终声呐框、训练头、推理配置、数值 λ、训练候选阈值和权重。 | 无法认证作者执行代码与原文简式逐行等价，也无法将 13.6 点在这些原因间唯一分摊。 |

依据是 CMOLD 发表版 PDF 的 §III–IV 和作者课题组页面；没有取得这篇论文的 LaTeX。CMHD 使用发表版 XML。本文的纸面同步保留既有 SimOTA、IoU 加权分类目标、COCO 初始化、预 NMS 置信阈值 .10、λ=1、余弦日程和独立后处理。主表使用按原研究留出标记核准的开发成员。初次复算的范围偏差见第 3 项。[CMOLD 发表版](../../ARTIFACTS.md#workflow-local-artifacts) · [作者课题组](https://rasspitu.github.io/publications/) · [代码审计与部署指纹](README.md)

MEGVII 的 YOLOX 官方头同样用前景数归一化 objectness，回归系数为 5，默认 IoU 损失为 1−IoU²。这两项本地行为有官方代码依据。CMOLD 作者是否在实际训练中替换了官方实现，仍缺其训练代码作证。[YOLOX 官方检测头](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/yolox/models/yolo_head.py#L360-L379) · [官方框损失](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/yolox/models/losses.py#L30-L33)

## 固定数据得到的结果

**1. 两项公式改变硬监督的梯度尺度，部分短程运行的学生未越过配对阈值。** 先在 Train4787 两个实训模型的 64 个固定配对上逐批复算。每批 67,200 个位置、72 个正例，原生 objectness 输出梯度比式 (21) 大 933.33 倍。末轮 C 的原生框损失是式 (23) 的 9.93 倍；在检测头输出上，软损失/硬损失的梯度范数比由 0.00977% 变为 0.09641%。这些是同一输出下的精确观测。[独立复算及范围](../../experiment/archive/cmold-reproduction-gap/hard-loss/README.md)

再在 Train2091 从相同 COCO 初始化实际更新，两个 seed 分开比较。沿 200 轮学习率日程的头两个完整 epoch，每臂 524 步，共 4,182 次图像访问。每次访问相机端都有候选。各 seed 内初始模型、访问顺序与每图镜像指纹完全一致；六个 Val725 终点的 12 项 COCO 指标均独立复算，最大误差 0。

| 完整 C 所用硬损失 | 有蒸馏配对的访问次数，seed 0 / 1 | 首次配对步，seed 0 / 1 | 第 2 轮 Val725 mAP，seed 0 / 1 |
|---|---:|---:|---:|
| 原 YOLOX | 4,083 / 4,089 | 10 / 7 | 14.48% / 33.42% |
| 只改式 (21) | 3,790 / 0 | 42 / 无 | 1.76% / 23.16% |
| 同时改式 (21)、(23) | 0 / 0 | 无 / 无 | 10.86% / 29.72% |

只改分母的结果有 seed 差异。同时改两项的这两次短程运行，524 步均没有 KD 更新。在已冻结的六个模型上重放相同 96 个训练对，固定真实 logits，只把 .10 降至 .01，双改组两个 seed 均从 0/96 变为 96/96 有配对；相机候选原先就存在。这个干预直接识别了阈值在已发生的无配对现象中的作用。[同步预登记](../../experiment/archive/cmold-reproduction-gap/training/protocol.md) · [逐轮证据](../../experiment/archive/cmold-reproduction-gap/training/prefix-results.json) · [同输出四阈值探针](../../experiment/archive/cmold-reproduction-gap/training/threshold-results.json)

独立 200 轮任务复用同 seed 0 的初始权重、前两轮图像顺序、镜像与学习率，但双改 C 在第 22 步就出现配对，首轮 1,851/2,091 次访问已激活。原实验允许非确定性 GPU 运算。严格确定性下又以相同 seed 0 对三种目标各独立重复两次，每组的逐批 K、末轮 raw 参数和验证预测均逐位相同。原生、只改分母、两式都改分别在第 10、66、30 步首次激活，4,182 次图像访问中分别有 4,087、3,641、3,638 次得到配对。纸面双改不必然关闭 KD；早期启用的时间与实际轨迹有关。[确定性复验登记](../../experiment/archive/cmold-reproduction-gap/training/deterministic-protocol.md) · [六臂逐位核验](../../experiment/archive/cmold-reproduction-gap/training/deterministic-results.json)

**2. 现有相机教师的瓶颈可以量化。** Train2655 教师在允许的 Val725 上，725 张均能给出同类框。实际 mAP 为 89.45%，用真值从既有候选挑最好的框、理想排序、删除误检，上界为 92.34%。原模型使用实际置信度逐条留一，剩余图像上的 pooled mAP 为 88.82–90.81%。十个阈值距满分的总差中，AP90 和 AP95 占 92.30%。这是在本地参考框上的高 IoU 候选几何限制。另一方面，Train4787 教师在 Val445 本来就有 96.57% mAP，同划分学生 A 到 C 仍只有 42.78% → 45.03%（+2.25 点）。这给出了教师总分达标仍未出现论文幅度的实测例子。[候选上界、留一与逐类读数](../../experiment/archive/cmold-reproduction-gap/teacher/README.md)

**3. 后处理能解释部分召回现象。** 检查 14 份允许开发集预测，任一图、任一类别最多只有 3–5 个框，按标准 COCO 的逐图逐类计法，第 11–100 名的新增召回为零。固定 Train4787 模型与 Val445，单关 NMS 即令 C 的这一增量从 0 变为 0.24 点，降低 score 并关 NMS、开放各类别后达到 1.73 点。八种同处理下的 C−A mAP 是 +1.13 至 +3.11 点，均未出现论文 +13.6 点。初次检索曾把既有 Val885 整体拿来复算，其中含原研究留出标记的 160 张；该偏差已登记。该项召回统计修订后只引用经筛选的 Val725、Val445 和 flyby224，那 160 张未做新推理。[后处理因子对照与范围更正](../../experiment/archive/cmold-reproduction-gap/recall/README.md)

**4. 声呐表示存在实际分布差。** 同一 Val445 的四条开发录音各取八张，在 raw 坐标训练的末轮 A/C 上，只将输入更换为用官方几何得到的扇形，并同步变换参考框。原生 32 帧的 mAP 是 46.48% / 56.38%；换图后是 5.34% / 4.26%。原生预测复算与历史对应子集一致；扇形图和框掩码与官方函数逐像素比对。该干预同时改变输入几何及其框坐标；它测得的是训练与评估表示不匹配的损失。它本身不能推出用扇形重新训练会提高成绩。[固定权重原始结果](../../experiment/archive/cmold-reproduction-gap/representation/results.json) · [同表示训练协议](../../experiment/archive/cmold-reproduction-gap/representation/training-protocol.md)

**5. 当前相机教师的类别输出，在同类内几乎可以互换。** 在 Train384 的 384 个固定训练对上，完整 C 的相机帧一一改配到其他录音的同类帧，所有帧的 K 不变，仍为每图 9 对。T=2 的分类概率平均绝对变化为 0.000509；把相机换成异类为 0.666004。固定声呐输出，分类 KD 从真配的 0.001020 变为同类置换的 0.001241，异类置换则为 16.481153。标签已经提供类别，而这个教师在其训练帧上的分类软信号主要随类别变化。其余逐图信息对终点 mAP 的影响需由配对训练控制识别。[准则、逐图配对和梯度](../../experiment/archive/cmold-reproduction-gap/pairing/README.md)

## 最近几轮结果如何放在一起

误配位置的梯度可单独检验。在同一纸面双改 C 的冻结输出上，742 个“相机命中、声呐 IoU<.10”位置全部是实际 SimOTA 分配的背景。其中 731 个位置的软 objectness 项推动提高学生置信度。只换硬 objectness 的分母，保持框损失、分类项、权重、分配和软目标固定，这 742 个位置中，总导数对应提高其置信度的格点由 **0 个变为 400 个**，反方向的翻转为 0。解析 BCE/MSE 导数和部署损失的 autograd 逐项相符。把这些 objectness logit 视为独立输出变量时，其梯度下降方向翻转。实际 SGD 更新还经过共享参数和动量。完整训练的 mAP 差同时包含框项和参数轨迹变化。[第 50 轮梯度与逐格点证据](../../experiment/archive/cmold-reproduction-gap/training/objectness-gradient-results.json) · [第 200 轮验证规则](../../experiment/archive/cmold-reproduction-gap/training/objectness-endpoint-protocol.md)

在 200 轮日程第 50 轮已经定位到一种实测失败。按原生 YOLOX 训练的 A/C 在 Val725 得到 60.36% / 59.86%，同时改式 (21)/(23) 得到 38.29% / 3.17%。在后一 C 的 725 张验证图中，631 张有同类 IoU≥.50 的预测，但只有 25 张把这样的框排在该类第一。每张图每个类别的置信度集合保持原样，仅把已有高分分给已有高 IoU 框，mAP 从 **3.17% 升到 19.18%**。完全理想选框排序的候选上界为 53.53%。原生 C 的同样重排仅使 59.86% 变为 59.93%。[首个共同节点](../../experiment/archive/cmold-reproduction-gap/training/ranking-first.json)

固定 96 个训练对和教师，按部署的 .10 阈值与真实 objectness 排名重放第 50 轮权重。原生 C 的 861 对中，**861 对**的师生框均覆盖各自目标（IoU≥.50）；纸面双改 C 的 865 对中，教师框 865 个命中，学生框仅 **19 个**命中，742 个学生框 IoU<.10。所有 865 个学生候选都给出了正确类别。由此能区分“类别传对了”与“分到的声呐位置也对了”。该检查使用冻结模型的 eval 模式与同一轮镜像，不能代替整次训练逐步追踪。[逐 rank 双端框、成员与权重](../../experiment/archive/cmold-reproduction-gap/training/rank-localization-050.json)

Train384 的 raw/fan 匹配训练八组全部完成。两个 seed 内原生图的 C−A 为 **+5.59 / −1.45 点**，改为训练、验证都用扇形图则为 **−10.88 / −10.99 点**。再把相同 raw 预测投到同一 fan 参考框上，C−A 仅变为 +5.36 / −1.72 点，说明两种训练的差别仍然存在。这个小样本对照不支持“只要改用论文图中所示的扇形表示，就能恢复 +13.6”。两种表示都未满足“两 seed 同时有正增益”，按登记规则结束相机同类错配训练分支。[八组终点、共同参考框对照](../../experiment/archive/cmold-reproduction-gap/representation/README.md) · [配对训练判定](../../experiment/archive/cmold-reproduction-gap/pairing/control-results.json)

- 对相机教师的验证成员也有单因素实测。同一份 Train1800 教师权重，保留 Val600 的 500 张，另外 100 张由一条燃烧弹录音换为另一条，mAP 从 82.66% 变为 89.22%（+6.56 点）。固定后一份 Val600 再换成最大条件支持组权重，读数为 93.44%（+4.22 点），AP90 和 AP95 分别高 20.49 和 18.16 点。原始预测、检查点和成员逐项核实。该对照量化了具体一次换录音的影响，作者的评估清单仍未知。[配对评分与数据核对](../../experiment/archive/cmold-reproduction-gap/teacher/common-validation.json)

- Train2655 同卡 Val885 的历史原图训练，C−A mAP 为 −4.19 / −0.27 点；同 seed 加声呐镜像后为 −0.84 / +5.67 点。已冻结的 Test885 镜像 C−A 为 +0.41 / +2.54 点。指标来自既有报告，本次不以该 Test 做模型选择。[原图与镜像审计](README.md) · [历史冻结评分](../../runs/sonar-teacher-cmold-2655/combinations/test885/README.md)
- 12 月 1 日已完成的三类 flyby 开发留出，完整 C 的 IoU≥.75 同类候选净增 4 / 5 张，但 mAP 与 AP75 增益随 seed 改变。独立 RGBS2K 已冻结评分的小框 AP75 为 +13.35 / −2.49 点。原始结果支持对场景和 seed 作限定。先前 B 去回归项改善属于同模态实验，与 C 的 objectness/class KD 分开解释。[近期受控实验](../../runs/sonar-teacher-cmold-2655/ap50-followup/README.md)
- 早期 200 轮 R0/R2 在本地 3,322/830 的同录音帧划分上已有三 seed 实验。本次只读取得六个原始 eval_val 汇总、训练日志和配置。由未舍入原数相减，gt=all 的 mAP 差为 **−2.11 / −0.57 / −2.44 点**（均值 −1.71），gt=blob 为 **−1.50 / −0.76 / −1.53 点**。旧报告的 −2.10 / −0.57 / −2.45 来自显示精度；该差异已保留。seed 0 两臂设备不同；后两次同卡。旧相机 S、阈值 .30、标签血缘和训练起点与当前不同。旧评估器通过 MMEngine load_checkpoint 加载，未按本工作流的逐 tensor 规则核定 actual raw/EMA。它证明项目曾跑足 200 轮仍无论文增益，轮数的单独影响需在当前实现与划分检验。[六组原指标与文件指纹](../../experiment/archive/cmold-reproduction-gap/teacher/legacy-200.json) · [旧报告 §6](../../ARTIFACTS.md#workflow-local-artifacts)
- 论文表 4 的相机三类 AP 为 97.56%、97.49%、91.86%，等权平均 95.6367%；即使考虑显示精度也到不了表 3 的 95.8%。若两表使用同一数据和标准 COCO 类等权口径，这两个数不能同时复算。该差异约 0.16 点，只影响对教师汇总精确值的解释。[表 3–5 原页](../../ARTIFACTS.md#workflow-local-artifacts)

能够认定的范围是上述本地模型、数据与评估口径。相机教师是否通过论文报告的数值、训练是否达到 200 轮、模型是否见过扇形声呐图，分别已有对照。作者未公开的训练与评估成员、完整伪标签、训练代码和候选配置，仍是验证其 +13.6 点为何出现所缺的直接证据。
