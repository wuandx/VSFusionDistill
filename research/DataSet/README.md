# 数据入口

## 大型数据的本机存放位置

本机 `D:\pby\data_processed` 已对照 7z 清单逐文件核验路径、大小和 CRC32，198,698 个文件共 64,916,497,799 字节全部匹配，已删除同名 7z。RGBS50 保留五个分卷与补包，frames 是训练用提取结果，缺少部分原始内容。

2026-12-16 将 archive 和 reviews 迁入 `D:\pby\sonar_detection_workflow` 同名目录，原路径使用目录联接。共校验 203,763 个文件的相对路径及大小。

- RGBS2K 与光学时序重建数据实际存放在 `D:\pby\sonar_detection_workflow\`。工作区的 `sources/rgbs2k` 和 `sources/camera_temporal_all` 是目录联接，Windows 与 WSL 均可沿原路径读取。
- RGBS50 原始分卷在 `D:\pby\RGBS50`，解包帧在 `D:\pby\RGBS50\frames`。2026-12-17 迁移后，`sources/rgbs50/frames` 通过目录联接访问，冻结清单仍在工作区。

## 2026-11-28 录音级 6:2:2 双端配对

56 条录音共 4,425 对，Train / Val / Test 为 2,655 / 885 / 885 对。 [双端数据与逐录音计数](paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/README.md)

## 2026-11-28 每条录音最多 85 对

从 5,868 对版减去 1,275 对。56 条录音保留 4,593 对，其中 52 条各 85 对。Train / Val / Test 为 2,655 / 935 / 1,003。 [双端数据及逐录音对照](paired_scene_coverage_compact/recording-repartition/recording-pairs-cap85/README.md)

## 2026-11-28 每条录音向 110 对补齐

从 4,787 对增补 1,081 对，保留 56 条录音，其中 51 条各 110 对。Train / Val / Test 为 3,380 / 1,210 / 1,278，共 5,868 对。 [新版数据和逐录音对照](paired_scene_coverage_compact/recording-repartition/recording-pairs-110-topup/README.md)

## 2026-11-28 稀疏录音逐时段复核

15 条稀疏录音按整段重叠时间轴复核，补入 188 对。密集录音上限调到 110，补回 706 对。共 56 条录音、4,787 对，Train / Val / Test 为 3,027 / 859 / 901。 [新版数据和逐录音对比](paired_scene_coverage_compact/recording-repartition/span-reviewed-pairs/README.md)

## 2026-11-28 补稀疏录音、减密集录音

复核 15 条稀疏录音，新增 154 对双端可用样本。密集录音各最多 90 对，最终收录 56 条录音、3,893 对，覆盖父版 Train / Val / Test 的 8 / 4 / 5 种场景。 [新版入口、两端 COCO 和逐录音计数](paired_scene_coverage_compact/recording-repartition/coverage-first-pairs/README.md)

## 2026-11-28 录音等量双端配对版

从 5,890 对录音级时间块划分派生，每条入选录音恰好 68 对，Train / Val / Test 为 1,768 / 476 / 408 对。包含两端图像、COCO、逐对索引和录音排除理由。 [数据入口](paired_scene_coverage_compact/recording-repartition/equal-pairs-68/README.md)

## 2026-11-24 录音级时间块划分

后续同场次开发对照使用 3,872 Train / 1,045 Val / 973 Test，共 58 条录音；三类的 Val/Test 各至少两条录音。[冻结清单、双端 COCO 和覆盖](paired_scene_coverage_compact/recording-repartition/README.md)

## 2026-11-24 UXO 连续录像分组审计

GoPro 分段按原录像编号合并后，已入组配对共四组可追溯来源，当前无法让 Train、Val、Test 各覆盖三类。原冻结清单继续对应既有实验。[来源、场景覆盖与数据缺口](reviews/uxo_capture_split/README.md)

## 2026-11-20 4,787 版当前划分

用户确认采用 4,787 Train / Val445 / Test608。Test 炸弹从 30 张增至 120 张，两条炸弹录音与 Train 仍共用 GoPro 母片。[浏览全部双端配对](../ARTIFACTS.md#workflow-local-artifacts) · [双端清单与复算](../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-20 燃烧弹双端配对扩充

新增 126 对带两端框的燃烧弹训练样本，Train 共 4,787 对，其中燃烧弹 1,633 对。沿用 Val535 / Test518。[增量、两端合并 COCO 与核验](../ARTIFACTS.md#workflow-local-artifacts)


## UXO 燃烧弹缺失录音 123215

双端目视审核新增 105 对推定配对，新版训练 4,661 对，其中燃烧弹 1,507 对。[训练清单与全部审核图](../ARTIFACTS.md#workflow-local-artifacts)


## 121739 推定配对数据交付

4,544 对基础版加 12 对新标注推定配对，生成 4,556 对训练版本。精确同步未知，两端原尺寸图像及标注已打包。[数据与审核](../ARTIFACTS.md#workflow-local-artifacts)


## 2026-11-20 UXO 120912 配对加入训练

12 对目视复核，新增 11 对，合并 4,544 对，Val535、Test518。120912 原属发布 val，曾用于补测，现计为新版训练录音。[数据与审核](../ARTIFACTS.md#workflow-local-artifacts)


## UXO 120653 配对数据已加入 #74 扩充版

2026-11-20，UXO 120653 已按发布的相机/声呐时间映射及逐对目视核查，49 对中纳入 43 对，6 对因相机原框上沿暂缓。已按实际训练的 4,490 对重新合并为 4,533 对（首版 4,244 对误用了旧底表）；新增录音 1、独立母片 0。 [数据与审核](../ARTIFACTS.md#workflow-local-artifacts)


[#74 燃烧弹扫拍增量](../ARTIFACTS.md#workflow-local-artifacts)增加 289 对已审核相机／声呐帧。提供增量与合并 Train COCO，后者共 4,490 对。

最新[三个低样本 flyby 场景补帧全量版](../ARTIFACTS.md#workflow-local-artifacts)共 **5,474 对**，train/val/test 为 **3,282 / 583 / 1,609**。它保留此前全量 train 的 3,251 对，新增 31 对少数场景帧。

[上一版已配对录音补帧](../ARTIFACTS.md#workflow-local-artifacts)逐对通过 97 对，主集 train/val/test 为 **2,092 / 249 / 249**，全量为 **3,251 / 583 / 1,609**。11 月 19 日开训所用的[场景分层主实验数据](../ARTIFACTS.md#workflow-local-artifacts)为 1,995 / 249 / 249，附同划分全量 5,346 对及 105856 待核验 20 对。保留 [5,335 对录音级 val 版](../ARTIFACTS.md#workflow-local-artifacts)、[5,355 对补帧版](../ARTIFACTS.md#workflow-local-artifacts) 与 [5,254 对母片分组版](../ARTIFACTS.md#workflow-local-artifacts)。旧 compact 的 4,201 / 535 / 518 对应已报告的基线。

| 入口 | 用途 |
|---|---|
| [paired_scene_coverage_compact/](../ARTIFACTS.md#workflow-local-artifacts) | 双模态原图、原标签与旧 compact 档案 |
| [camera_compact_trainval/](../ARTIFACTS.md#workflow-local-artifacts) | 旧 compact 相机训练与验证输入 |
| [sonar_compact_trainval/](../ARTIFACTS.md#workflow-local-artifacts) | 旧 compact 声呐训练与验证输入 |
| [compact_test518/](../ARTIFACTS.md#workflow-local-artifacts) | 当前已使用的test输入及冻结材料 |
| [reviews/](reviews/README.md) | 当前人工审核、24张独立重标注及诊断 |
| [sources/](sources/README.md) | 来源、处理血缘及历史清单依赖，不是额外推荐的数据版本 |
| [archive/](../ARTIFACTS.md#workflow-local-artifacts) | 历史候选、失败控制与审核证据 |

新版复用已有图像与标签，双模态 COCO 和配对成员另存。历史记录内旧路径可用`python tools/maintenance/resolve_workspace_path.py <旧路径>`定位。旧camera_annotation_review的63,014张可重建预览已清理；原图、标注、来源CSV、审核备注及QA保留。
