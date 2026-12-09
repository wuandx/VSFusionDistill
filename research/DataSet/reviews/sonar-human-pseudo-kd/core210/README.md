# Train2091 · Core210 声呐标注

扩展版见 [Core420](../core420/README.md)，保留以下 210 张的原记录。

保留 Core86 的全部 86 个成员、框和类别，再从同一冻结 Train2091 的 25 条录音补 124 张。最终三类各 70 张。补图在录音内兼顾时间、原框位置、尺度和局部回波对比。固定成员后，agent 逐图查看主体回波裁图及旧框，44 张改框、31 张在容差内保留、49 张边界不确定并沿用旧框。类别使用冻结训练登记。新增标注为 agent 辅助复核。文件中的 `file_name` 相对于 [冻结配对数据根目录](../../../paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/)。

[Core210 COCO](train2091-core210.coco.json) · [124 张选择依据与指纹](selection.json) · [逐图旧框、复核框和状态](review.json) · [读图边界记录](observations.json) · [训练及评测协议](../../../../experiment/plans/sonar-core210.md)

从工作区运行 `python DataSet/reviews/sonar-human-pseudo-kd/core210/select_frames.py /tmp/sonar-core210-review` 可重建编号核对图。图轴以旧框左上为 0、右下为 100。`publish.py` 将复核边界换回原图像素，并沿用 Core86 的每边 3 px 或框跨度 5% 容差。
