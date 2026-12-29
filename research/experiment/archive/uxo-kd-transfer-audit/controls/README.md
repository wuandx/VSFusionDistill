# SonarAug 下 A–E 对照的准备情况

2026-12-28 · [训练设计和判据](../../../plans/uxo-sonaraug-kd-controls.md) · [本次离线核查方案](protocol.md) · [历史分析](../README.md)

## 已有端点

只读核验 Wave 2 的 B0-SonarAug、C1-orig-SonarAug、C1-zs-SonarAug。三组各 8 个种子，24 份末轮 raw 权重与状态、历史摘要哈希一致，状态和 Val1531 预测与上次独立复算的记录一致。共同的 COCO 初始化文件、GPU 类型、拆分路径、9050 步、50 轮、确定性字段、batch 和翻转标志已核对。已记录的初始化哈希对应初始化文件，并非每次训练的全部初始模型状态。D、Z-score 组的 16 份训练记录指向同一教师权重及同一缓存。[完整清单](reuse.json)

此前的诊断只取得未增强组缓存。此次从项目约定的 5090 工作目录只读取回 [Wave 2 原训练缓存](../../../../ARTIFACTS.md#workflow-local-artifacts)，SHA-256 为 `eda7b7a304c58d3bc98812427850bc2debc01b305eecebcde92dc9175f1286b8`，与这 16 份状态完全匹配。现有远端与本机 6 份训练相关脚本逐字节一致，无法仅据此证明训练当时没有版本差异。未增广与增强组缓存的候选数逐帧一致，但仅 1 帧的 objectness logits 和 1,323 帧的分类 logits 逐元素相同，不能直接混用。[源文件对照](source-check.json)

## 本次准备了什么

增强组实际缓存的 1,445 个首位候选全都分对，T=2 平均真类概率 99.856%。全部 13,012 个可用格中 13,011 个类别正确，平均真类概率 99.310%。原版 D 到同类均值 C 的平均总变差距离为 0.01120，D 到 E 的 8 张表为 0.01147–0.01205。距离度量软分布差异，不能解读成准确率百分点或独立贡献。教师见过这些训练图。训练中学生是否也选中这些格仍取决于自身响应。[候选级统计](targets.json)

- [分类目标和置换索引](../../../../ARTIFACTS.md#workflow-local-artifacts)是新的只读输入，尚未接入训练。使用 NumPy 的 `allow_pickle=False` 读取。以 sample_id 查找下标，不能按打乱后的批次序号索引。
- `sample_id`、`gt_class`、`teacher_count` 对齐原 Train 名单。类别顺序见 targets.json，名次和下标均从 0 开始。`source_cache_sha256` 校验绑定的原缓存。
- `C_logits[i, :k]` 已按原版 T=2 损失入口处理，直接替换同图缓存三元组的第二项。独立使用双精度和录音表重算，回转到目标概率后的最大绝对误差约 1.34×10⁻⁸。
- `E_donor_index[seed, i, r]` 给出同名次供体 j，取旧缓存第 j 帧的分类 logits 第 r 行。原始缓存的第一项 objectness 和第三项候选数只取第 i 帧。k 之外的 −1 是填充值，不能用作 Python 下标。八套表由独立固定的随机数生成，和训练随机数分离。`fixed_mask` 标记两个保留位。
- 未运行任何优化步骤。直接调用仓库原损失函数，使用固定的合成学生 logits 检查全部和部分配对两种情况，包含空配对样本。B 关闭额外类别损失后不再向合成分类 logits 传递该项梯度，B、C、D、E 的 objectness 损失和梯度逐元素一致。C、E 相对 D 的分类梯度差与计算公式最大误差低于 1×10⁻⁹。不能将此读作已训练模型的梯度或性能。

## 复核

[离线核对代码](../../../../ARTIFACTS.md#workflow-local-artifacts)只依赖原有本机产物和已取回的训练缓存。从工作流根目录依次执行归档中的 reuse.py、targets.py、verify.py，后两份用 PyTorch CPU 与 NumPy。前两份会重新生成当前核验目录的派生记录，verify.py 仅读取。归档不含训练入口。只读核对未访问测试样本、推理或计分，没有修改基线脚本及原研究目录。
