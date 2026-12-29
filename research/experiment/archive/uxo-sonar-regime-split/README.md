# UXO 声呐分档审查（2026-12-12）

为「方向一：构造一个纯声呐会识别错、相机仍然可用的数据集」做的**目视 + 客观指标**审查。产出是 [recording-pairs-sonar-regime-20261212](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212/README.md) 的划分依据。

只读来源版 [recording-pairs-6-2-2](../../../DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/README.md)，未修改其任何文件。未训练、未评价任何模型。

## 做法

1. 逐录音抽 7 帧声呐图，叠本模态 GT 框，按类别拼成联系表（`evidence/sonar_*.png`，共 6 张，覆盖全部 56 条录音）。同样抽 5 帧相机图拼对照表（`evidence/camera_*.png`）。
2. 对每条录音抽 20 帧算客观指标：框外背景均值 `bg_mean`、背景噪声 `bg_std`、行均值起伏 `stripe`（条纹/多径强度）、目标/背景对比 `contrast`、GT 框宽高中位数。结果在 `evidence/per-recording-sonar-stats.json`。
3. 目视分档，再用指标交叉核对；两者的分组一致。

脚本：[make_sonar_sheets.py](make_sonar_sheets.py) · [make_sonar_stats.py](make_sonar_stats.py)。相机联系表由 `make_sonar_sheets.py` 改数据源与版式得到，未单独存档脚本。

## 结论

**UXO 的声呐不是一类一档。** 每类内部有 2–3 档外观完全不同的声呐，而 `standard|L_to_R` 场景内的相机图几乎一致（同一支架、同一光照、同一取景，只有物体朝向和标定方块在变）。所以「相机同、声呐异」的条件确实成立。

| 类别 | 声呐档 | `bg_mean` | `bg_std` | `stripe` | `contrast` |
|---|---|---:|---:|---:|---:|
| 航弹 | `clean_arc` 干净黑底 + 孤立弧形亮带 | 12.6–13.3 | 5.8–6.0 | 0.6–1.1 | 1.3–2.9 |
| 航弹 | `multipath_stripe` 强多径条纹 | 9.7–10.5 | 12.7–14.2 | **8.6–9.8** | 4.5–5.2 |
| 航弹 | `floor_ellipse`（H=603） | 11.1 / 27.2 | 16.8 / 7.2 | 14.2 / 1.0 | 2.7 / 1.0–1.3 |
| 航弹 | `floor_flyby`（H=771，gt_w 仅 36–37） | 27.2 / 5.2 | 7.1 / 10.3 | 0.7 / 7.9 | 1.7 / 5.7 |
| 迫击炮 | `bright_large` 明亮大目标（gt_h 121–182） | 5.8–9.4 | 7.5–14.4 | 3.8–9.8 | 3.1–5.0 |
| 迫击炮 | `gray_fog` 灰雾小目标 | **26.9–27.4** | 7.0–7.1 | 0.6–0.9 | **0.6–1.4** |
| 迫击炮 | `fence_stripe` 栅栏条纹（gt_w 37） | 8.1 | 12.1 | **8.4** | 4.9 |
| 燃烧弹 | `clean_bright` 干净黑底亮目标 | **3.6–4.1** | 7.6–8.3 | 4.5–6.3 | 5.7–6.6 |
| 燃烧弹 | `gray_fog` 灰雾 | **26.8–27.5** | 7.0–7.4 | 0.7–1.3 | **0.7–2.0** |
| 燃烧弹 | `heavy_stripe` 强条纹 | 4.9–9.2 | **9.7–18.4** | **7.0–15.3** | 2.9–5.7 |

## 对方向一的意义

`gray_fog` 档（`bg_mean`≈27、`contrast` 0.6–1.0）目标几乎淹在噪声里，是最难的，而它在来源版里**同时存在于 train 和 val/test**。这解释了为什么纯声呐 AP50 能到 97 分——train 把每一档都见过了。把非清晰档从 train 拿掉，val/test 上声呐才会真的犯错。

## 相机侧的例外

`floor|ellipse` 与 `floor|flyby` 录音的相机也不同（物体躺在池底、相机俯视、偏蓝），不只是声呐不同。但它们与同类仍是同一相机类别，因此仍纳入划分。若后续要求「相机外观也一致」，需要把这两档单独处理。

## 局限

- 分档是目视判断加指标交叉核对，不是聚类算法的输出；边界录音（如迫击炮 `103407`，`bg_mean` 18.1，介于两档之间）按目视归入 `gray_fog`。
- 指标在每条录音抽 20 帧上计算，不是全量。
- 未验证本划分下声呐实际会掉多少分——这需要训练后才能知道，本轮未做。
