# 历史baseline结果与数据版本发布

## 2026-12-09 当前代码、实验记录与 DA-CMOLD 工作稿

从独立干净 worktree 以快进方式更新 GitHub `main`（`d47f596..ed8e191`），全部改动严格限制在 `research/`（2,369 个文件变更）。本次纳入 DA-CMOLD 阶段 0–2.5 代码、运行摘要、前置自检、双 seed 汇总（`seed 0` 与 `seed 1`）及阶段 2.6 预登记 `selftest.json`、论文内部工作稿 `da_cmold_manuscript.md`、阶段手册 `da_cmold_paper_notes.md` 与 `figures/` 七幅图表及制图脚本，同时发布 2,077 口径五 seed CMOLD 对照与 Test885 只记分记录、实例对齐／质量感知蒸馏（D/E/W-iou）、Core86/Core210/Core420 伪标签质检、RGBS2K 外部候选定位复验及最新看板源码。模型权重（`.pth` / `.pt`）、原始图像视频、内网/Tailscale 端点以及当前后台运行中的 `da-cmold-phase26` 临时训练目录留在本地环境。 [GitHub 研究入口](https://github.com/wuandx/VSFusionDistill/tree/main/research) · [提交 ed8e191](https://github.com/wuandx/VSFusionDistill/commit/ed8e191da21b58bbb7006f7786d0d1791be4c6d4)

静态核验通过 5,777 条产物 SHA-256 哈希、3,622 份 JSON、29,579 行 JSONL、4,155 条本地链接、340 份新增或更新 Python 文件 AST 语法及 34 项看板单元测试。GitHub API 确认 `main` 指向 `ed8e191da21b58bbb7006f7786d0d1791be4c6d4`，并在线比对根目录两份原 `README`、`research/README.md`、`research/BASELINES.md`、`research/paper/da_cmold_manuscript.md`、`research/experiment/results-2026-12-09.md` 与 `research/runs/da-cmold-phase25/README.md` 远端字节逐位一致。原仓库根 README 与模型代码保持原样；发布过程未启动训练或 GPU 推理，也未干扰后台进行中的 `b1-warm` 训练。 [导出脚本](../../experiment/archive/publish-workflow-2026-12-09.py)

## 2026-11-30 当前代码与实验记录

从独立发布检出以快进方式更新 GitHub `main`，改动集中在 `research/`。Train2655 / Val885 / Test885、Train4787 多候选、Train1800 配对相机及 `110049` 开发留出各保留自己的协议。发布训练、评价、诊断和看板脚本，以及冻结划分、COCO 元数据、配置、存档预测、结果与失败记录。原图、视频、权重、工作站连接配置和运行缓存留在原环境。发布文件中已知端点已替换为占位符，部分本地链接改指产物说明。 [GitHub 研究入口](https://github.com/wuandx/VSFusionDistill/tree/main/research) · [提交 d47f596](https://github.com/wuandx/VSFusionDistill/commit/d47f59649362973835059fd2c669919ac6b56915)

核验通过 3,169 条产物哈希、2,628 条本地链接、1,859 份 JSON、26,218 行 JSONL、2 版划分成员和双端 COCO 计数。核对 1,764 个暂存文件逐字节匹配，319 份新增 Python 文件可解析，10 个实验模块可导入，34 项看板测试通过。GitHub API 确认 `main` 指向发布提交，并比对七个文件的远端 blob。根目录两份 README 与原仓库模型代码保持原样。发布未执行新训练或 GPU 评测。 [导出脚本](../../experiment/archive/publish-workflow-2026-11-30.py)

## 2026-11-14 首次发布

2026-11-14。用户确认继续使用现有VSFusionDistill仓库，补充“主要是历史的一些模型的baseline数据”，并明确实验结果与数据集/划分两者都要。本次是整理与发布，不是新实验。

## 已发布

- 仓库：[wuandx/VSFusionDistill](https://github.com/wuandx/VSFusionDistill)。
- 默认分支：`main`；发布提交：[`aef874bbcd6ffb3d551212ab6fa6442c06d8f9c2`](https://github.com/wuandx/VSFusionDistill/commit/aef874bbcd6ffb3d551212ab6fa6442c06d8f9c2)。
- [历史模型结果](https://github.com/wuandx/VSFusionDistill/blob/main/research/BASELINES.md)：13条既有评测记录，按早期同录音val、3000对recording-level split、4081对scene扩充版分组；train自评、val、test及AR@1/100分别列出。
- [对应数据集与划分](https://github.com/wuandx/VSFusionDistill/blob/main/research/DATASETS.md)：4152帧train+val池、3000/4081/5229对版本的成员、协议、标签元数据、manifest及本地来源说明。全量图像、视频和权重未上传，没有新建完整数据包下载地址。
- `research/`内保留精选报告、脚本、原始结果JSON与核验记录；root README更新为研究阅读入口。早期README保存在`README.legacy.md`，中文旧入口增加版本提示，早期论文草稿标明未同步5229对。

早期原代码成绩保留历史评测checkpoint身份，不冒称本次actual raw补评。3000/4081对主表取已核验的`*_actual_raw_epoch200`，旧EMA误命名产物及更正继续保留。当前5229对教师只有已有启动记录，本次未实时查询远端、不认证其当前运行或完成状态、不填新AP。

## 工作目录与Git历史

原研究代码`D:/agent_workspace/水下/声呐目标检测/code/VSFusionDistill`保持原位、只读，HEAD仍`4fadd06829c6c738977639a55b6e44ad0e35ac44`、status clean。未在那里切分支、fetch、暂存或提交。

独立克隆位于`publication/VSFusionDistill/`，本地分支`docs/research-workflow-progress`。从原代码HEAD继承历史，再增加发布提交；原HEAD相对远端main的27条历史提交沿祖先关系保留。推送采用`git push origin HEAD:main`，无force、无删除、无重写。既有exp分支未改动，没有向upstream仓库写入，也没有发送消息。

工作流本身仍不是Git仓库，`publication/`已加入本地`.gitignore`。原代码checkout、workflow和发布checkout是三个不同角色；发布checkout的origin才是此次GitHub更新落点。

## 核验

- 1403条导入文件记录的发布SHA256通过；gzip数据元信息解压后与原JSON源hash一致。
- 在加入最后核验JSON之前，检查619份JSON、1351个本地链接，1415个research文件与Git index字节一致；约48.8 MB研究文件，无checkpoint、视频、完整图像集或依赖二进制。
- 原有`aodet/configs/tools/scripts/tests/env/third_party/doc`相对原代码HEAD无本次改动；已有模型代码和配置原样保留。
- GitHub API确认main指向发布提交；远端README、BASELINES、DATASETS与baselines.csv逐字节匹配本地。
- 历史本地缺失/未发布资源链接指向ARTIFACTS说明，映射保存在publication-link-rewrites.json；记录中的绝对路径仍是历史运行位置，不代表跨机器可直接运行。

此次只从明确非test的原代码旧eval_val结果、配置及train+val frame_split读取必要历史产物。workflow独立600/715 test结果与标签元数据是此前已授权生成的历史文件；未读取原研究保留test的图像或混合标注，没有模型推理、重新COCOeval、训练、重分或调参。

## 后续更新

训练和数据处理继续沿现有workflow路径，避免影响正在使用的冻结路径。新结果先登记`experiment/results.md`、`evaluation.md`与对应报告，再同步必要文件到发布checkout的`research/`；更新BASELINES/DATASETS入口、源hash清单和发布说明，核验后在发布checkout提交并推送main。

发布不是自动同步。不要在workflow根目录直接执行`git push`，也不要把整个DataSet/runs或publication目录递归复制进仓库。`prepare_github_research_release.py`是首轮导出工具，会拒绝覆盖既有research；不能为更新而删除已发布历史。`add_historical_baseline_release.py`记录本次补充结果/数据的生成方式；重复发布前应按实际变更范围更新脚本和快照，而不是盲目重跑数据/训练工具。

本次工具为`tools/maintenance/prepare_github_research_release.py`与`tools/maintenance/add_historical_baseline_release.py`；发布checkout中的`research/verify_publication.py`只做静态核验，不启动模型。本地首页旧文保留于`experiment/archive/workflow-readme-before-github-publication.md`。

## README保留与客观描述修订

用户明确要求保留原README并采用客观描述。已在提交`63ae625a2db4941d00747929a438fa80f2449ac6`恢复仓库README.md和README.zh-CN.md，与原代码4fadd06的Git原文逐字节一致；本地workflow README也从首轮发布前快照恢复。新增研究内容继续独立放在research/，删除本次新增的冗余README.legacy.md。导出脚本不再覆盖根README，新增发布说明没有面向特定读者的措辞。静态核验通过；GitHub API确认main与两个README原文。此项明确更新上文首轮“改首页”和后续维护首页的做法；后续只维护新增研究入口，不改原README。
