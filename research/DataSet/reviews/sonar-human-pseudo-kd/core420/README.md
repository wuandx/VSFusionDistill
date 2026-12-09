# Train2091 · Core420 声呐核心标注

[同批 1,671 张的 Core210/Core420 伪标签候选与质检](pseudo-labels/README.md)

2026-12-05。保留已有 Core210，并从冻结 Train2091 的 25 条训练录音补 210 张，三类各补 70 张。先在每条录音补两张底四分位弱回波，再按录音内未充分覆盖的时间、框位置、尺度、宽高和回波对比补齐。优先与该录音已选帧相隔至少 8 个原序号。Core210 与既有框差异作为补样的辅助排序。选图只使用训练数据。

agent 逐张从声呐回波核对原框。边界按连续主体，排除可分离拖纹和散射，沿用 Core210 的容差和边界不确定时保留原框的规则。画框以原图坐标保存。类别来自冻结的训练登记，并与该帧的相机登记核对。原图、旧标注与 Core210 的原有成员供验收对照。此次交付核心标注，后续训练和扩标的指标另行验证。

全部 420 张覆盖 25 条训练录音，每条 15–20 张，三类各 140 张。原 Core210 的 210 条图像记录和 210 条标注逐项相等。新增 210 张中改框 93 张，77 张在容差内保留原框，40 张边界不确定并沿用原框。新增有 71 张底四分位弱回波，202 张与选择时同录音已入选的帧至少相隔 8 个原序号。所有 420 张图像的文件指纹、框边界和类别均通过核验。现有纯声呐 loader 实读 420 张、53 批，逐框对回原图并检查全部类别。Core420 与冻结 Val725 的录音互斥。[核验记录](verification.json) · [实际 loader 核验](loader-check.json)

[Core420 COCO 标注](train2091-core420.coco.json) · [新增逐帧旧框和复核框](review.json) · [冻结选片与来源指纹](selection.json) · [逐图边界记录](observations.json)。COCO 中的 `file_name` 相对于[冻结配对数据根目录](../../../paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/)。

从工作区运行 `python -B DataSet/reviews/sonar-human-pseudo-kd/core420/select_review.py /tmp/sonar-core420-review` 可重建编号核对图。图轴的 0、100 分别对应旧框的两边，预览增益只影响显示。`publish.py` 将目视边界换回原图，保留可追溯的审核状态。
