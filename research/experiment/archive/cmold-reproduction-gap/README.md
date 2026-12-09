# CMOLD 复现差距的验证材料

[复现结论及论文出处](../../../复现/sonar-paper-alignment/cmold-reproduction-gap.md)

| 问题 | 协议与原始证据 |
|---|---|
| 200 轮最终结果与本地原因是什么？ | [全部终点、候选及梯度验证](training/README.md) · [独立 COCO 结果](training/full-results.json) · [删一录音](training/recording-sensitivity.json) |
| 相机教师是否足够强、差在什么 IoU？ | [留一录音、固定候选上界与逐阈值 AP](teacher/README.md) |
| 旧 200 轮结果是否真的存在？ | [两台设备六组 eval_val 原指标、日志与配置指纹](teacher/legacy-200.json) |
| 纸面公式和已部署 YOLOX 的梯度差多少？ | [真实固定训练批次](hard-loss/README.md) |
| 为什么本地没有表 5 第 11–100 名的额外召回？ | [固定候选复算和八组同权重后处理](recall/README.md) |
| 改公式后相机还能传多少软监督？ | [训练协议](training/protocol.md) · [六个短程终点原始评分](training/prefix-results.json) · [阈值探针](training/threshold-results.json) · [确定性重复规则](training/deterministic-protocol.md) |
| 原生成像与扇形成像会改变什么？ | [同帧同权重与匹配训练](representation/README.md) |
| 同类内不同录音的相机能否提供近似软目标？ | [384 对逐图置换及配对训练](pairing/README.md) |
| 本地和远端有哪些终点已经完成？ | [最近已核验的运行状态](training/progress.json) |
| 纸面公式下得到的低分来自缺框还是排错名次？ | [候选重排协议](training/ranking-protocol.md) · [第 50 轮预测的独立复算](training/ranking-first.json) · [蒸馏训练样本上的两端定位检查](training/rank-localization-protocol.md) |

训练脚本、GT、每图预测、评分与权重身份分开保留。5090 新训练工作目录为 `/root/wzl/cmold-gap-2091`；5060 Ti 的训练数据与权重为 WSL 的 `~/workspace/data/cmold-gap-raw-fan-384`。
