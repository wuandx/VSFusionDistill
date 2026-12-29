# 测评协议记录（2026-12-10 至 2026-12-29）

## 2026-12-14 · RGBS50 v2

[冻结协议](plans/rgbs50-c2kd/README.md) 末节覆盖候选计数。固定末轮 raw，在 6518 张声呐跟踪目标可见的 Val 图上做 pooled COCOeval，7 类，主比较 M4−A0。光学教师独立使用 4082 张 Val 光学图。跨集合 SHA256 重复为零，不保证采集独立或全场景标注完整。Test 不进入本次训练与验证。

## 2026-12-14 · A本机迁移补充

本机RTX5060 Ti继续A批次，训练batch8/9050步不变。A0 seed8复用5090有效末态，仅本机补Val，标明训练设备混杂；A1–A4主比较在本机同卡。验证保留原batch16，仅workers4→0、pin_memory true→false；原图、score .01/NMS .65/maxDets100与pooled COCOeval保持。不声称Train batch4/1诊断数值等价，保留停止日志。未读Test。详见[迁移登记](plans/uxo-sonar-regime-aux-kd.md)。

## 2026-12-14 · A0–A4执行协议已生效

用户明确启动后冻结15臂（seed8/9/10）于同一5090 D v2执行，50轮/9,050步actual raw。主比较A3−A1、pooled Val1531 mAP@[.5:.95]，原坐标score .01/NMS .65/maxDets100；次指标和固定操作点沿修订计划。三种子仅探索，末轮前不选优、不追加确认。数据仍为指定声呐分档划分，Test不读取；身份未核实仅作发布配对代理、A4未控相机质量。[执行前登记、闸门与后续判据](plans/uxo-sonar-regime-aux-kd.md)

## 2026-12-14 · 声呐分档研究计划审查与未来A协议草案

本次仅复核既有阶段2。旧阶段主端点仍为pooled Val1531 AP50，保留8种子配对t区间；本次从status补算mAP不改变旧判据。Train/Val录音互斥不等于source_group独立。未重新读取测试内容或记分。

后续A拟以pooled Val1531 mAP@[.5:.95]、A3−A1为主，原图本端GT、score .01/NMS .65/maxDets100；固定操作点.25/IoU .50，配对种子和录音簇区间分开。该方案尚有数据身份/ROI读出/缓存/置换/确定性闸门，属于未运行预登记草案，不覆盖历史冻结协议。[完整条件与停止线](plans/声光蒸馏与融合实验方案-声呐分档审查修订-20261214.md)

## 2026-12-11 · RGBS2K 独立录音准入与冻结评分

成员按原视频或采集日志核对，独立性须覆盖训练和历次方法开发。验证前固定录音、时段、原生框及空帧。沿用既有 RGBS2K 评分器与末轮权重，按录音报告同候选改类、候选替换、全体召回和误报。现有 92 帧只提供开发参照。训练期光学蒸馏另以同款声呐学生的无 KD、真配 KD、错配 KD 验证。[详细协议与评分器指纹](archive/paired-optical-class-confusion/rgbs2k-b0-lite/mechanism/independent-recordings/README.md)

## 2026-12-11 · 预算差距的分步原因检验

沿用 Train2091、Val725 原框、三个配对种子和九条录音的原重采样方案。先检查低预算学生的候选覆盖与排序，再在 210 张预算补齐类别 KD × objectness KD 的四组因子对照；中间预算固定为 315 张、用原双项 C。按预设条件比较最低实测达标预算，训练以末步为准。[分步预登记](plans/sonar-budget-mechanisms.md)

## 2026-12-11 · G1 Path A 同快照配对评测

按 12 月 10 日的执行协议，每个 seed 从同一份第 15 轮末完整状态分叉，比较第 50 轮的六份 Val885 预测。固定原坐标 pooled COCOeval，area=all，maxDets=100。单列两条迫击炮弹录音 101416（81 帧）、101622（80 帧），分别对本录音的真值类别评价。差值先按未舍入读数配对相减，再计算三种子均值 ± 样本标准差。[事前协议](plans/da-cmold-geom-patha-fork.md) · [核验结果](../runs/da-cmold-geom/patha-fork/README.md)

## 2026-12-11 · RGBS2K 整帧类别偏移与局部位置关联的机制评估

固定原 1,259/92 成员、三种子末轮、AP50 与类别无关匹配规则。原声呐候选 ID 的 logit 分差审计、经阈值与 NMS 后的目标级错对四格分别评分。阶段 3 只在训练集拟合声呐到相机的中心映射，用训练块折外残差定半径。候选级真配、局部错配、同覆盖整帧对照使用相同前端与门值规则。阶段 4 在观察第一次局部结果后登记 19 个额外跨块置换，其范围按同一池内开发集解释。[阶段设计](archive/paired-optical-class-confusion/rgbs2k-b0-lite/mechanism/protocol.md) · [额外置换协议](archive/paired-optical-class-confusion/rgbs2k-b0-lite/mechanism/stage4-protocol.md)

## 2026-12-11 · RGBS2K 多目标开发帧上的纯声呐 B0 与双输入 Lite

固定同一声呐种子的实际末轮与同一声呐 GT，以 92 对开发帧为总体、90 对双端共享多类为子组。常规 pooled COCO AP50 与固定操作点分列。操作点以 score≥0.25、类别无关 NMS 0.65 后每帧最多 100 个候选，按 IoU≥0.50 做类别无关一对一匹配，先最大化命中数，再最大化总 IoU。报告共同定位四格、全体召回与误报。真配、固定跨编号块错配、缺 RGB 旁路均复用实际末轮。缺少独立录音标识，保留各个种子的观测和三种子等权均值。全体为零空帧，空帧误报率无分母。[数据与训练协议](archive/paired-optical-class-confusion/rgbs2k-b0-lite/README.md) · [独立评分实现](archive/paired-optical-class-confusion/rgbs2k-b0-lite/eval/README.md)

## 2026-12-11 · 双路整帧选路的告警评分

冻结 Val725 sample 和每路原生框，score≥0.50、同类且本端 IoU≥0.50，一个帧内物体最多计一次命中，额外输出计 FP。逐录音比较 G/L 和 FP 新增/消除，各光学合成条件分开；计数表留一整条录音，仅用其他八条 d0 标定，再用全九条 d0 的冻结表作 RGBS2K Val210 开发外推。与声呐 COCO AP 的汇报口径分列。独立连续录音与目标级配对另有数据准入条件。[执行前协议](archive/camera-sonar-decision-stages/protocol.md) · [逐阶段提示词](archive/camera-sonar-decision-stages/next-prompts.md)

## 2026-12-10 · Core210 / Core420 声呐标注预算与光学教师

在同一 Train2091、同一 Val725 原框上完成 210/420 两档纯声呐自训练与光学 KD 的配对比较。以各 550＋550 步 actual raw 末态为主，保留第 550 步纯监督强基线。预设目标 AP50 90%，相对高预算纯声呐的容差为 AP50 1 个百分点、各类 R50 2 个百分点。跨种子比较和按录音配对重采样的程序按事前协议执行。[冻结方案与停止条件](plans/sonar-core-label-budget-kd.md) · [运行入口](../runs/sonar-core-label-budget/README.md)
