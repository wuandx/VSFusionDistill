# CMOLD 独立复现的本机接入

## 论文与工作目录

本轮给独立 Agent 的输入为出版社 PDF 原件和 PHY 的 UXO 官方发布数据。Agent 从空白上下文启动，按路径白名单读取。2026-12-06 首次接入时，独立工作目录与现有研究目录并列。2026-12-26 已迁入工作流，见[迁移记录](README.md)。Agent 与协调者共享底层文件权限，读取范围由任务约定和盘点记录约束。

- 当前[独立工作目录](../../ARTIFACTS.md#workflow-local-artifacts)为 `D:\agent_workspace\水下\声呐目标检测_workflow\复现\cmold-independent\reproduction`
- 工作副本 `CMOLD.pdf`，只读，SHA-256 `F60D51937D9864C6AA6B2C35D610F7BEBA575F5C53B93F19ADD7B7099DB64D41`
- 论文 DOI `10.1109/ACCESS.2026.3666096`，IEEE Access 出版页码 27339–27353。[论文出版记录](https://doi.org/10.1109/ACCESS.2026.3666096)

## PHY 数据

本机压缩包与 [DFKI 的 Zenodo v1.1 发布清单](https://zenodo.org/records/13778485) 逐包核对文件大小和 MD5。

| 白名单输入 | 发布 MD5 | 核验 |
|---|---|---|
| `D:\pby\data_export_recordings.7z` | `30c45956c0d034c27e3988711195c8c6` | 匹配 |
| `D:\pby\data_export_polar.7z` | `6e785ffd07bbab4f491794c2244df478` | 匹配 |
| `D:\pby\data_export_calibration.7z` | `bb7641890899bf424e3eeb242509f261` | 匹配 |
| `D:\pby\data_processed.7z` | `2b9ef16c763a6964c608ed99a9cd1edb` | 匹配 |

`D:\pby\data_processed\` 的 `aris`、`gopro`、`gantry` 和 `matches.csv` 提供原始解包的只读入口，正式使用其中任何文件前按归档核对。独立 Agent 的档案目录盘点见[原始数据清单](../../ARTIFACTS.md#workflow-local-artifacts)。训练和测评尚未启动。

## 5090 工作站

- `workstation.example.invalid` 的 Windows SSH 主机名为 `AMHS`。按现有主机指纹和登录密钥通过只读检查。
- Windows `nvidia-smi` 识别 RTX 5090 D v2，驱动 591.86，显存 24,455 MiB。首次检查占用 123 MiB，GPU 利用率 0%。调度时需重查。
- Windows 有 Python 3.11。该解释器当前查无 `torch`、`torchvision`、`cv2`。
- 远端 WSL 列表可返回，`Ubuntu-22.04` 显示 Stopped。运行 `/bin/true` 的探针超时，GPU 探针退出并报告 `Wsl/Service/CreateInstance/ERROR_TIMEOUT`。5090 的训练环境仍需通过实测。

待确认方案包含在同一台 5090 上使用兼容的隔离 PyTorch 环境，并在训练前验证 CUDA、数据读取、评估器与持久运行入口。
