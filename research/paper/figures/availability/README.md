# 光学可用性论文配图

[论文](../../../ARTIFACTS.md#workflow-local-artifacts) · [组会讲稿](../../../ARTIFACTS.md#workflow-local-artifacts)

- visibility.png 是生成式概念插图，借鉴 [Hendrycks 与 Dietterich 图 1](https://arxiv.org/pdf/1903.12261#page=3) 的并列展示方式，无数据含义。
- paired 和 conditions 各提供 PNG、SVG、PDF。运行 `python paper/figures/availability/plot.py` 从 CSV 重建。依赖 NumPy、Matplotlib。横轴 d0–dinf 为离散条件。
- scores.csv 共 123 行数据。base 来自 runs/uxo-sonar-regime-kd-stage2 下 24 份 status.json 的 final_pooled。oracle 来自 [9 组固定候选诊断](../../../runs/uxo-sonar-regime-fusion-lite/oracle-cls-val1531.json)。90 行光学条件来自 5090 的 runs/uxo-sonar-regime-fusion-lite/pilot 各运行 status.json 中的 final_val1531.levels。按 b0_ckpt 文件名核对运行身份，使用第 20 轮。AP 已乘 100，gate_mean 是原始比例，缺失为空。只重算汇总差值，未重新运行 COCOeval。
- 先按 arm、seed 配对，再对差值求均值。八种子配对区间使用均值 ± 2.364624 × 样本标准差 / √8。交互为同种子 C1-zs 的 d0−base 减 B0 的 d0−base。表内使用原始精度计算后四舍五入。
图 2 architecture.png 为生成式双分支结构示意图，图 3 和图 4 分别对应 paired 和 conditions。
