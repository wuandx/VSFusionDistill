# Core210 与 Core420 的训练伪标签候选

两份 COCO 标签来自同一批 1,671 张 Core420 之外的 Train2091 声呐图。每个文件收录 score≥0.50 且框坐标有效的最高分候选。Core420 有 1,652 张，Core210 有 1,664 张，两套共有 1,645 张过线。没有过线框的图逐张登记在成员文件中。标签中的 `file_name` 相对于冻结配对数据根目录。[Core420 COCO](core420-top1.coco.json) · [Core210 COCO](core210-top1.coco.json) · [成员及 SHA256](membership.json) · [配对数据根目录](../../../../paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/)

下游纯声呐 A 的启动条件未达到。过线伪框保留模型原类和原坐标，训练质检发现 Core420 在 105230 有集中漏检和错类。[质检证据](../../../../../experiment/archive/sonar-human-pseudo-kd/core420/pseudo-audit/README.md)
