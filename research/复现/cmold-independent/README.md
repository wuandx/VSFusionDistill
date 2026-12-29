# CMOLD 独立复现归档

[工作目录](../../ARTIFACTS.md#workflow-local-artifacts) · [首次预检](CMOLD-independent-preflight.md) · [本机与 5090 接入](local-access-2026-12-06.md) · [执行记录](../../ARTIFACTS.md#workflow-local-artifacts) · [迁移清单](migration-2026-12-26.json)

本轮已于 2026-12-08 [停止补标和新训练](../../experiment/plans/turbidity-aware-fusion-cmold-plan.md)。[冻结验证集](../../ARTIFACTS.md#workflow-local-artifacts)保留 738 张。[补标记录](../../ARTIFACTS.md#workflow-local-artifacts)显示已完成 7/26 批，保留 1,731 张正框草稿。[人工画框记录](../../ARTIFACTS.md#workflow-local-artifacts)保留逐次修订。

## 2026-12-26 本机路径迁移

| 用途 | 路径 |
|---|---|
| 当前目录，相对于工作流根目录 | [复现/cmold-independent/reproduction/](../../ARTIFACTS.md#workflow-local-artifacts) |
| 历史记录中的原本机前缀 | `D:\agent_workspace\水下\cmold-independent-reproduction\` |
| 现在使用的本机前缀 | `D:\agent_workspace\水下\声呐目标检测_workflow\复现\cmold-independent\reproduction\` |
| 5090 上的独立目录，保持原状 | `D:\cmold-independent-reproduction\` |

本机原目录已整体移入工作流，旧位置没有保留链接。查阅旧记录时只替换原本机前缀，其余相对路径不变。17 份历史 JSON 和日志、6 份发布快照保留原文，文件列表见[迁移清单](migration-2026-12-26.json)。旧 JSON 中记录的本机路径按上表换算后均已核实存在。

## 核验结果

- 移动前后逐项核对 81,918 个文件与 5,478 个目录（含根目录）。文件 ID、相对路径、大小、修改时间与 SHA-256 全部一致。
- 随后更新工作流 8 份 Markdown 的 215 处路径，含交接文档的同步冲突副本。复现目录内仅修改盲审提示词的工作目录和说明、画框工具查找共享代码的方式，以及两个 Python 环境的 30 个配置、启动脚本和安装记录文件。其余 81,886 个文件的 SHA-256 与迁移前相同。
- 画框工具用日志副本回放 32 次保存，生成的快照与原件逐字节一致。通过本地 HTTP 接口核对全部 25 张图片与标注，24 张有框，1 张待定。服务已关闭。
- CPU 和 CUDA 环境均通过 PowerShell 激活、PyTorch 与 TorchVision 导入、`run_cmold.py --help` 和 `torchrun --help` 检查。两个环境的可选诊断命令 `torchfrtrace` 均缺少 `tools.flight_recorder`。迁移前清单和原包文件列表中均无此模块。未安装新依赖，未启动训练或评分。
