# UXO 录音级时间块划分

按配对数做到 6:2:2，共 56 条录音、2,655 / 885 / 885 对。 [6:2:2 数据版](recording-pairs-6-2-2/README.md)

2026-12-12，在 6:2:2 版上按声呐分档重分配角色：train 只留各类目标清晰的那一档，1,445 / 1,531 / 1,449 对。图像与标注复用来源版，只放清单。 [声呐分档候选版](recording-pairs-sonar-regime-20261212/README.md) · [分档依据](../../../experiment/archive/uxo-sonar-regime-split/README.md)

按每条最多 85 对减量后保留 56 条录音，其中 52 条等量，共 2,655 / 935 / 1,003 对。 [每条最多 85 对版](recording-pairs-cap85/README.md)

向每条 110 对补齐后有 51 条达到目标，56 条共 5,868 对。Train / Val / Test 为 3,380 / 1,210 / 1,278。 [每条录音向 110 对补齐的数据版](recording-pairs-110-topup/README.md)

逐时段复核后保留 56 条录音，Train / Val / Test 为 3,027 / 859 / 901 对。增加稀疏录音的取样，并补回一部分密集录音原配对。 [逐时段复核版](span-reviewed-pairs/README.md)

按录音覆盖优先重新抽帧的版本保留 56 条录音，共 2,465 / 735 / 693 对。 [补稀疏录音、减密集录音](coverage-first-pairs/README.md)

此前按每条录音等量抽帧的双端版为 1,768 / 476 / 408 对。 [每条 68 对](equal-pairs-68/README.md)

2026-11-24，冻结供后续本地 A/B 对照的划分。共 58 条声呐录音、5,890 对。相机和声呐共用相同样本与集合角色。路径以工作流根目录为基准。

| 集合 | 录音数 | 炸弹 | 迫击炮 | 燃烧弹 | 配对数 |
|---|---:|---:|---:|---:|---:|
| Train | 34 | 1,425（11 条） | 963（10 条） | 1,484（13 条） | 3,872 |
| Val | 11 | 310（5 条） | 266（2 条） | 469（4 条） | 1,045 |
| Test | 13 | 308（5 条） | 350（4 条） | 315（4 条） | 973 |

Train 覆盖原有八种场景。Val 有三类常规左右扫拍和炸弹贴底椭圆。Test 有三类常规左右扫拍、炸弹贴底 flyby 和燃烧弹常规 flyby。迫击炮的 flyby 配对有限，留在 Train 保持训练场景覆盖。迫击炮 Test 来自 101840、102106、102500、102700 四条，配对数分别为 157、4、185、4。两条主要录音分别占 45% 和 53%。燃烧弹 Test 最大一条占 199/315（63%）。

## 数据和分组依据

- 复用原冻结清单的 5,840 对及双端框，每条原有录音重看一张中位样本叠框。两条 GoPro 来源仍为推定的燃烧弹录音 121739、123215，共 117 对，仅进入 Train。
- 新开放的 16 条中，原研究留出的 10 条各按发布映射抽四个时刻，目视查看双端并重画可见框。收录 38 对，125236 边缘两帧因目标出画或边界不足被排除。173615 复用已核验 12 对。共新增 11 条、50 对。新框来自本次助理目视标注，缺专家复核与逐帧同步验证。
- 173329、100927、101131、110229、110411 的连续配对或声呐主体边界仍缺足够证据，已逐条排除。抽查图可见目标的个别时刻保留为后续复核材料。
- 每个来源组在 ARIS 时间序上切连续块，同一录音、登记重复录音、精确重复图像归同一角色。优先覆盖 Val/Test 的三类常规扫拍和可用困难条件，并避免类内单条录音超过 80%，再优化配对比及跨角色间隔。最短相邻跨角色 ARIS 时间间隔约 45.6 秒，ARIS 时间间隔不作 GoPro 独立来源证明。
- 核对六份 COCO、路径、图像尺寸与框边界。配对、录音、已知发布视频片段和双端精确文件或解码像素哈希均无跨集合重叠。完整 GoPro 录像来源仍跨集合，部分图像有既有开发使用史。这个 Test 用于同场次开发对照。

## 清单

| 集合 | 配对 ID | 相机 COCO | 声呐 COCO |
|---|---|---|---|
| Train | [Train](../../../ARTIFACTS.md#workflow-local-artifacts) | [相机](../../../ARTIFACTS.md#workflow-local-artifacts) | [声呐](../../../ARTIFACTS.md#workflow-local-artifacts) |
| Val | [Val](../../../ARTIFACTS.md#workflow-local-artifacts) | [相机](../../../ARTIFACTS.md#workflow-local-artifacts) | [声呐](../../../ARTIFACTS.md#workflow-local-artifacts) |
| Test | [Test](../../../ARTIFACTS.md#workflow-local-artifacts) | [相机](../../../ARTIFACTS.md#workflow-local-artifacts) | [声呐](../../../ARTIFACTS.md#workflow-local-artifacts) |

[逐录音归属](../../../ARTIFACTS.md#workflow-local-artifacts) · [冻结哈希与各类逐录音配对数](../../../ARTIFACTS.md#workflow-local-artifacts) · [逐样本血缘、排除项与图像指纹](../../../ARTIFACTS.md#workflow-local-artifacts) · [事前规则及冻结前修订](../../../experiment/plans/uxo-recording-repartition.md)

重建时先运行 [stage.py](../../../ARTIFACTS.md#workflow-local-artifacts) 解码发布 SD 片段和 ARIS 源帧，再运行 [build.py](../../../ARTIFACTS.md#workflow-local-artifacts) 应用 [目视框](../../../ARTIFACTS.md#workflow-local-artifacts) 与分块约束。旧划分 4,787 / 445 / 608 的清单和既有结果按原协议保留，本次无模型训练或评价。
