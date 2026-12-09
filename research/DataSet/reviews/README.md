# 当前审核与诊断

[Core96 助手逐图复核版](sonar-human-pseudo-kd/core96/assistant-review-v1/README.md)含全 96 张独立修订 COCO、LabelMe 文件及逐帧理由。

[96 张声呐训练图人工标注起始包](sonar-human-pseudo-kd/core96/README.md)已从现有核心集抽出，含 LabelMe 可编辑旧框、原始 COCO 与逐张复核清单。

286 张训练图新增原框与声呐伪标签逐图对照，可筛选 8 张错类、66 张 IoU 低于 0.75 的样本，或按目视边界判读筛选。[逐图对照](../../ARTIFACTS.md#workflow-local-artifacts) · [复核记录与训练结果](../../experiment/archive/sonar-human-pseudo-kd/label-components/README.md)

完整开发验证集的 725 张已完成连续可见主体回波复核，旧标签保留，修订版独立冻结。[新旧 COCO 和复核记录](../../experiment/archive/sonar-human-pseudo-kd/full-dev-725/README.md) · [725 张逐帧浏览](../../ARTIFACTS.md#workflow-local-artifacts)

## 2026-12-03 · 连续主体回波参考框 v1

53 张开发帧已逐帧复核，48 张另存修订，5 张沿用旧框。[逐张翻图](../../ARTIFACTS.md#workflow-local-artifacts) · [新旧 COCO 与冻结预测评分](../../experiment/archive/sonar-human-pseudo-kd/continuous-echo-53/README.md)

## 2026-12-03 · 声呐双人盲标

Val725 中的九条录音分层抽取 54 张，R1、R2 使用独立编号和顺序。按人分别记录边界习惯及不可定位，完成后回评同一批冻结预测。[标注入口与本地评分](sonar-human-pseudo-kd/README.md)

## 2026-12-03 · UXO 4,425 对逐帧浏览与问题清单

[原图、双端框与纯声呐 A / CMOLD C 对照](uxo-4425-pair-review/index.html) · [核查范围、来源与留出差异、逐帧结果](uxo-4425-pair-review/README.md)。默认打开开发 Val725，可手动切换全部 4,425 对。

## 2026-11-27 · 录音与抽帧对照

按共同配对 ID 冻结分时段、最大条件支持和 300 对换帧三个 Train1800/Val600 候选。换帧组与最大条件支持组的 Val 文件相同，逐录音训练数相同。从 21 条 Train 录音找到 11,245 个可关联原发布相机框与声呐帧的额外时刻，抽查的 68 对中 63 对通过源检查。 [抽帧与补框证据](../../ARTIFACTS.md#workflow-local-artifacts) · [分时段](../../ARTIFACTS.md#workflow-local-artifacts) · [最大条件支持](../../ARTIFACTS.md#workflow-local-artifacts) · [300 对换帧](../../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-27 · 相机先验收的配对 Train1800 / Val600

从冻结 Train3872 内按配对和采集条件构造独立录音留出的较小候选。2,400 张相机框均与归档原 SD 标注核验一致。 [清单与血缘](../../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-26 · E1 相机可见边界独立盲审

从固定 Train3872/Val1045 各抽 72 张，盲审包留存备查。当前分析优先复用已有复核。 [盲审包与作答方式](../../ARTIFACTS.md#workflow-local-artifacts) · [旧记录复用](../../runs/recording-repartition-5890/camera-precision-next/box-complementarity.md)

## 2026-11-26 · 相机发布框的录音间差异

从固定 Train3872／Val1045 按录音和时间抽取 18 张，留存隐藏发布框的编号图、助手可见主体紧框和逐边对照。 [复核记录](../../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-24 · UXO 三类论文规模候选划分

在冻结 Train3872 内生成三份各 1,800 对的训练候选，使用同一份 Val600 和完整 Val1045。逐录音筛选证据、配额与训练集场景覆盖已登记。 [清单和复算](../../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-24 · 新划分相机教师误差与 UXO 补样审核

第 50 轮教师复跑相机 Val1045，总体 mAP 85.18%。燃烧弹 469 帧中，16 帧最高分框判成航空炸弹，467 帧最高分框 IoU≥.75，122 帧有同类框 IoU≥.90。旧 126 对已在当前冻结清单中。197 个同来源相机候选没有合格的声呐插值锚点，另逐图核验并形成 5 对目视声呐框试做包，可复建 3,877 对候选 Train。无独立新来源或专家复核，未训练，原冻结版本仍用于既有实验。 [审核和试做数据](../../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-20 燃烧弹双端配对扩充

34 对已审核历史配对及 92 对新复核配对加入 4,661 Train。相机沿用发布框，声呐框有逐对审核记录。[两端数据与审核](../../ARTIFACTS.md#workflow-local-artifacts)


## UXO 燃烧弹缺失录音 123215

双端目视审核新增 105 对推定配对，新版训练 4,661 对，其中燃烧弹 1,507 对。[训练清单与全部审核图](../../ARTIFACTS.md#workflow-local-artifacts)


## 121739 推定配对数据交付

4,544 对基础版加 12 对新标注推定配对，生成 4,556 对训练版本。精确同步未知，两端原尺寸图像及标注已打包。[数据与审核](../../ARTIFACTS.md#workflow-local-artifacts)


## 2026-11-20 UXO 120912 配对加入训练

12 对目视复核，新增 11 对，合并 4,544 对，Val535、Test518。120912 原属发布 val，曾用于补测，现计为新版训练录音。[数据与审核](../../ARTIFACTS.md#workflow-local-artifacts)


## UXO 120653 配对数据已加入 #74 扩充版

2026-11-20，UXO 120653 已按发布的相机/声呐时间映射及逐对目视核查，49 对中纳入 43 对，6 对因相机原框上沿暂缓。已按实际训练的 4,490 对重新合并为 4,533 对（首版 4,244 对误用了旧底表）；新增录音 1、独立母片 0。 [数据与审核](../../ARTIFACTS.md#workflow-local-artifacts)


- [#74 燃烧弹扫拍 289 对审核与导出](../../ARTIFACTS.md#workflow-local-artifacts)已覆盖全部候选，含双端带框审核图、逐对血缘和增量／合并 Train COCO。

- [#74 燃烧弹扫拍双端抽帧](../../ARTIFACTS.md#workflow-local-artifacts) · [289 个候选帧号及审核状态](../../ARTIFACTS.md#workflow-local-artifacts) · [12 对已抽帧的来源与映射](../../ARTIFACTS.md#workflow-local-artifacts)。直接读取 D:/pby/data_processed 的 matches、ARIS FrameTime、PGM 和 GoPro SD。三条 #74 train 录音的 293 个既有配对锚点全部复算一致。在相邻锚点相距 3–12 个声呐帧时各取一个未用中点。每条按扫拍进度选四对实际解码，双端可见，尚未画框。其余 277 对仅核过索引。使用发布映射，未独立测定同步误差。

用户24张独立重标注位于grenade_blind_reannotation_pilot。

[返回数据入口](../../ARTIFACTS.md#workflow-local-artifacts)

- [compact_camera_grenade_box_review](../../ARTIFACTS.md#workflow-local-artifacts)
- [compact_sonar_val_error_review](../../ARTIFACTS.md#workflow-local-artifacts)
- [grenade_blind_reannotation_pilot](../../ARTIFACTS.md#workflow-local-artifacts)
- [grenade_label_context_review](../../ARTIFACTS.md#workflow-local-artifacts)
- [sonar_manual_curation](../../ARTIFACTS.md#workflow-local-artifacts)
- [grenade_annotation_origin_pilot](../../ARTIFACTS.md#workflow-local-artifacts)
- [燃烧弹三条录音独立画框](../../ARTIFACTS.md#workflow-local-artifacts)
