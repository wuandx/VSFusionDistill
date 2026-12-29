# UIEB（Underwater Image Enhancement Benchmark）外部光学实拍验证来源

- **原论文**：Chongyi Li et al., *An Underwater Image Enhancement Benchmark Dataset and Beyond*, IEEE Transactions on Image Processing (TIP), vol. 29, pp. 4376–4389, 2020 (arXiv:1901.05495).
- **官方主页**：https://li-chongyi.github.io/proj_benchmark.html
- **本机获取镜像**：`https://huggingface.co/datasets/Hikari0608/UIEB`（通过 `hf-mirror.com` 下载全部 4 个官方 `parquet` 分片，4/4 分片 SHA-256 精确匹配上游 LFS OID 后解包 `raw-890/` 全部 890 张原始真实海洋实拍图，逐张 `PIL.verify()` 与 SHA-256 记录于 [manifest.json](manifest.json)，随后清理冗余 `parquet/` 分片）。
- **项目角色**：严格只读、零训练外部光学压力集，用于检验 [DA-BLOG v2 局部空域安全阀](../../../experiment/plans/wave9a-dablog-v2-gspatial-phaseA-20261228.md) 在真实复杂自然海底（珊瑚礁、碎石、海草、气泡与自然浑浊场景）下的防误伤边界与跨相机散射响应。不参与任何模型训练或测试集选择。
