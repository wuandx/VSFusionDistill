# 来源与血缘

保留当前数据引用的来源和处理证据；这些不是当前训练输入。冻结JSON保留旧路径，可用迁移查询工具定位。

[返回数据入口](../README.md)

## 2026-11-19 外部燃烧弹光学来源核查

#74 的 grenade 对应原论文图 2、表 I 的 Phosphor bomb INC 30lb Mk III。按具体型号及英德文名称查找水下光学序列，本次确认可新增的独立常规左右扫拍为 0 条。[原作者论文 PDF](https://www.dfki.de/fileadmin/user_upload/import/15133_20240801_oceans24_uxo_dataset_full.pdf)

- Miami MUMIC，Bear Cut，2025-05-14，Plot 1 Configuration 1。独立实拍，有两种焦距的 Canon 和 GoPro JPG。核读场次 README 和标注包内两份点云颜色表，两表列出相同的 15 个 ID 与 RGB，含 target_1_1 至 target_1_4，未给出型号。README 列出的图像掩膜为 18 mm 与 24 mm 两组。缺目标编号与类别的对应证据，常规左右扫拍也待核实。[大学发布记录](https://scholarship.miami.edu/esploro/outputs/dataset/Miami-Underwater-Munitions-Images-from-Bear/991032829504802976) · [场次 README](https://g-a7618b.e6ceda.75bc.gaccess.io/20250514/bearcut/plot1_m1/README.txt)
- Udine 水下 UXO 数据集。发布分类表将相关目标合并为 UXO，页面说明下载受限。未核实燃烧弹单独标签和连续扫拍。[作者发布页](https://lambda-iot.uniud.it/uxo_dataset/)

- [uieb](uieb/SOURCE.md) · UIEB 890 张公开真实海洋光学实拍图（仅作 Wave 9A 局部空域安全阀复杂底质防误伤与外部验证，不参与训练）
- [燃烧弹独立录音扩充来源核对](../../ARTIFACTS.md#workflow-local-artifacts)
- [camera_more_recordings_candidate](../../ARTIFACTS.md#workflow-local-artifacts)
- [camera_temporal_all](../../ARTIFACTS.md#workflow-local-artifacts)
- [expanded_paired_coverage_candidate](../../ARTIFACTS.md#workflow-local-artifacts)
- [expanded_paired_recordings](../../ARTIFACTS.md#workflow-local-artifacts)
- [four_recording_paired_annotation](../../ARTIFACTS.md#workflow-local-artifacts)
- [mortar_flyby_recovery](../../ARTIFACTS.md#workflow-local-artifacts)
- [110411 迫击炮 flyby 双端标注候选](../../ARTIFACTS.md#workflow-local-artifacts)
- [paired_assistant_mortar_late_review](../../ARTIFACTS.md#workflow-local-artifacts)
- [paired_assistant_truncated_review](../../ARTIFACTS.md#workflow-local-artifacts)
- [paired_expanded_resplit_review](../../ARTIFACTS.md#workflow-local-artifacts)
- [paired_maximal_scene_coverage_work](../../ARTIFACTS.md#workflow-local-artifacts)
- [paired_new_recording_arc_review](../../ARTIFACTS.md#workflow-local-artifacts)
- [paired_scene_coverage_compact_work](../../ARTIFACTS.md#workflow-local-artifacts)
- [paired_weak_scene_coverage_pan_split](../../ARTIFACTS.md#workflow-local-artifacts)
- [scene_stratified_mortar_recovered_candidate](../../ARTIFACTS.md#workflow-local-artifacts)
- [scene_stratified_paired_expansion](../../ARTIFACTS.md#workflow-local-artifacts)
- [scene_stratified_recording_candidate](../../ARTIFACTS.md#workflow-local-artifacts)
- [sonar_model_registration_consistency](../../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-20 燃烧弹录音筛选

燃烧弹扩充优先寻找独立采集录音，停止在已有录音中补相邻帧。按 GoPro 母片及已知同场次关系核对独立性；同母片切出新 recording ID 仍归原来源组。
