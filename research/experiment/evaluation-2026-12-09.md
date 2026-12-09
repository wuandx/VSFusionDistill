# 测评协议记录（截至 2026-12-09）

## 2026-12-07 · Test885 固定置信度后融合

复用冻结 Test885 声呐 A 和相机 M 的末轮预测，配对身份、权重来源、标注与预测指纹先核对。沿用 Val885 门槛 .50 和冲突系数 .25，按同一 Test885 声呐标注做 pooled COCOeval。主读数为真配融合减纯声呐的 mAP@[.5:.95]。置换与缺相机为对照。 [事前冻结](plans/sonar-2655-score-fusion-test885.md)

## 2026-12-06 · Core420 合并集直接续训

固定 420 张复核核心和 1,654 张 Core420 伪框，加载已验收第 550 步 actual raw，新建相同配方的 SGD，累计续训 10,350 步。用同一工作站和冻结 Val725 原框对续训前后做 pooled COCOeval，AP50 为主，附 AP75、mAP@[.5:.95] 和逐类 AP50/AP75。同一评估集上的 1,654 张伪框 A 作为历史参照，训练集与起点均有差异。[协议](archive/sonar-human-pseudo-kd/core420/merged-finetune/protocol.md) · [独立评分核验](archive/sonar-human-pseudo-kd/core420/merged-finetune/verification.json)

## 2026-12-05 · Core210/Core420 的 1,654 张同成员框对照

两臂用同一批经过录音类别筛框和盲审的训练成员，共用核验类标，仅替换各自的声呐框。固定 5090 D v2、YOLOX-S、相同初始化、seed 0、原生损失、50 轮和 10,350 步。用第 50 轮 actual raw 对完整 Val725 原框做 pooled COCOeval，AP50 为主，附 AP75、mAP@[.5:.95] 与逐类 AP50/AP75。[启动前冻结协议](archive/sonar-human-pseudo-kd/core420/paired-a/protocol.md) · [完成核验](archive/sonar-human-pseudo-kd/core420/paired-a/verification.json)

## 2026-12-05 · Core420 与 Core210 的训练伪标签质检及 A 启动条件

两份第 550 步 actual raw 推理同一 1,671 张，score≥0.50 且框有效的首框用于评估和导出。几何以旧训练框为参照，类别以冻结登记与配对 RGB 为参照。82 张分层盲审覆盖 25 条录音。启动下游 A 需要全量 IoU≥0.50 和 IoU≥0.75 的正确类首框均至少持平，且无明显单录音回退。A 的评分冻结为第 50 轮 actual raw 的完整 Val725 原框 pooled COCOeval。[启动前冻结协议](plans/sonar-core420-pseudo-a.md) · [质检与停点](archive/sonar-human-pseudo-kd/core420/pseudo-audit/README.md)

## 2026-12-05 · Core420 与 Core210 初始声呐检测器

沿用同卡 Core210 的初始化、YOLOX-S、原生损失与 550 步预算。Core420 对照唯一改动为原样保留 Core210 并加入 210 张复核图。主指标使用第 550 步 actual raw 的完整 Val725 原框 pooled AP50，并列 AP75、mAP@[.5:.95] 与逐类 AP50。[启动前冻结协议](plans/sonar-core420.md)

## 2026-12-05 · 1,863 张同成员的纯声呐 A 伪标签对照

两臂以相同 COCO-S 初始化使用同一 1,863 张训练图，分别载入 Core86 和 Core210 的过线首框与预测类。原生 YOLOX-S 损失，seed 0、640、batch 8、无增广、50 轮 11,650 步。完整 Val725 原框 pooled COCOeval、第 50 轮 actual raw 为主。报告 AP50、AP75、mAP@[.5:.95] 及逐类 AP50/AP75。[启动前冻结协议](archive/sonar-human-pseudo-kd/core210/paired-a/protocol.md)

## 2026-12-05 · Core86 与 Core210 训练伪标签质检

对 Train2091 去掉 Core210 的共同 1,881 张，用两份已验收权重和相同推理参数。全量按 score≥0.50 的首框与冻结旧框核对，另作事前分层的 82 张匿名几何和独立 RGB 类别复核。[质检协议与停止条件](archive/sonar-human-pseudo-kd/core210/pseudo-audit/protocol.md)

## 2026-12-05 · Core86 与 Core210 初始声呐检测器

同一 GPU、YOLOX-S、COCO-S 初始化、seed 0、无增广、550 次更新，使用第 550 步 actual raw。按完整 Val725 原框 pooled COCOeval 列 AP50、AP75、mAP@[.5:.95] 和逐类 AP50。历史 Core86 单列。停在 210 张对照验收，420 张由用户决定。[冻结协议](plans/sonar-core210.md)

## 2026-12-05 · 5090 polar2 seed 0 A/C

同成员、同卡和同起点比较 polar2 A/C，第 200 轮 actual raw 用完整 Val725 polar2 坐标框独立重算 pooled COCOeval。small 和 medium 面积档缺测。并列本机 raw seed 0 时同时标明设备差异。 [本对协议与证据](archive/cmold-2077-paper-alignment/polar2-seed0-5090/README.md)

## 2026-12-04 · 新版 2,077 张合并集 CMOLD 五对 A/C

同一合并集微调末轮起点、同一相机教师，seed 0–4 各自 A/C 仅改变是否加入 CMOLD。学生各 200 轮、52,000 次更新。用完整 Val725 原框和第 200 轮 actual raw，逐对列 mAP、AP50、AP75 的绝对值与 C−A 百分点。五对汇总 mAP 配对差的均值、中位数、范围、为正个数及删去最大增益的均值。预登记优先 C 须至少四对为正、均值为正、删去最大增益后均值仍为正。历史 −1.33 点只作背景。[完整协议](archive/cmold-2077-paper-alignment/protocol.md)

## 2026-12-04 · Train2091 原生 C 配对种子复验

新增 seed 2、3、4，每个 seed 同时比较纯声呐 A 和原生 C。沿用原协议的完整 Val725 原框和第 200 轮 actual raw，先列新增三对，再加入 seed 0、1。若五对中至少四对的 mAP 差为正、平均差为正且删去最大差后平均仍为正，则优先 C。AP75 单列。[冻结协议](archive/cmold-single-loss/native-seeds-234/protocol.md)

## 2026-12-02 · 单项公式与两个训练 seed 的比较

主比较均使用同一卡、同一 Train2091/Val725 与固定相机教师。两个 seed 各自包含原生、仅式 (21)、仅式 (23)、双改，各有纯声呐 A 和完整 C。每臂 52,400 步，第 200 轮 actual raw 为主终点。对每个 seed 既报固定其他因素时两个单项的简单效应，也报两条公式的交互，按同硬损失的 C−A 另算蒸馏收益。历史非确定性四组与本轮严格确定性分列。原生检测头另做相同网格的几何/响应交换及逐图消失、新增，按九条录音、四个来源限定结论。[冻结协议](archive/cmold-single-loss/factorial/protocol.md) · [独立质疑](archive/cmold-single-loss/independent-review.md)

## 2026-12-02 · CMOLD 终点、候选上界与面积缺测

固定自己划分的 A 为参照检验作者表 5 的 +13.6 个百分点。Train2091 的四个长程模型使用相同 seed、末轮 actual raw 和九条录音的 Val725。另对每条录音做一次成对删除并重新计算 pooled COCO。候选上界允许用真值删除误检、理想排序，图内同类换序只置换已有分数。原始检测模型的两类反事实分别报告。同一真值被重复用于诊断，所有数字属于开发集。原生与扇形训练使用两个 seed、Train384/Val445；扇形坐标没有 COCO 小/中面积档 GT，相关 AP、AR 差和差中差记 N/A。相机错误配对的额外训练有事前触发条件，未触发。[终点与复算](archive/cmold-reproduction-gap/training/README.md) · [共同坐标与缺测更正](archive/cmold-reproduction-gap/representation/README.md)

## 2026-12-01 · CMOLD 论文公式与数据表示的同步验证

Train2091/Val725 固定最近开发划分、相机教师、640 输入与同 seed 镜像，先对 200 轮日程的 524 步前缀分开验证 objectness 分母和框损失，再用 52,400 步的 actual raw 分离硬目标与 KD 效应。阈值探针只改同输出的候选筛选。Val445 的 score/NMS/类别数敏感性使用相同检测头输出；图像表示实验对同一 raw 矩形取官方 polar2 映射包络，并分开报告换图推理和同表示训练。新增训练和主表按原研究留出标记过滤，合规 Val725 只含九条开发录音。首版 885 预测复算的范围偏差及修订保留。[训练登记](archive/cmold-reproduction-gap/training/protocol.md) · [早期重复性](archive/cmold-reproduction-gap/training/deterministic-protocol.md) · [后处理登记](archive/cmold-reproduction-gap/recall/postprocess-plan.md) · [表示对照](archive/cmold-reproduction-gap/representation/training-protocol.md)

## 2026-12-01 · RGBS2K 外部候选定位复验

在官方 Train 内固定 856 个训练、210 个开发图像 ID。两端同类单连通掩码转本模态原图框。正式外部声呐输入固定为作者 `SNR/Viss` 的 brass 图，相机教师复用相同训练成员的末轮 raw。比较 5090 上两个 seed 的 A 与完整 CMOLD，各 5,350 步。四份末轮 raw 核验后才首次读取官方 Test，执行相同样本规则，以两个 seed 的小框 AP75、同类 IoU≥.75 覆盖和理想排序小框 AP75 判断。尺度阈值来自 Train 类内框面积比例。开发拆分按 ID 哈希，未获独立采集组信息。线性 8 位试跑仅用于开发核验。 [原外部比较协议](plans/sonar-kd-rgbs2k-transfer.md) · [正式输入协议](plans/sonar-kd-rgbs2k-brass.md)

## 2026-12-01 · UXO 尺度、三类 flyby 和 B 框项对照

Val885 九条合格录音按各自原框面积比例取小、大各 239 对。三类 flyby 224 对使用 Train2091 的独立训练清单，原样本与训练样本录音互斥，部分登记采集来源可重叠。框项实验另用 Train2315 和固定 Val725。比较按各自设备与同 seed 末轮 raw，对开发存档固定后处理候选的理想排序只用于诊断。 [计划](plans/sonar-kd-ap50-experiments.md) · [实际口径和证据](../runs/sonar-teacher-cmold-2655/ap50-followup/README.md)
