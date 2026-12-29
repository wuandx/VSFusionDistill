## 2026-12-15 · 困难声呐分档退化相机

[评价配置]（历史看板） · [验证结果]（历史看板）。远端探针在训练期间从已完成轮次的日志读取 Val1531 d0 mAP、AP50 和 AP75，末轮状态写出后以原始精度替换日志读数。评价配置展示验证 batch 16、workers 0 和关闭 pin memory。

[融合 seed 1]（历史看板） · [融合 seed 2]（历史看板） · [十档相机验证]（历史看板）。seed 0 沿用原串行任务。其末组保存后，5090 的交接任务启动 seed 1 和 seed 2 两个独立队列。探针按 seed 检查实际进程和日志，当前组显示进度，后续组显示在「5090 融合队列」。

## 2026-12-15 · RGBS50 守护状态

当前训练卡从本机 guard.json 读取恢复状态。只公开状态标签。超过 90 秒未更新时提示待确认。操作说明见 [运行记录](../runs/rgbs50-c2kd/README.md)。

## 2026-12-14 · RGBS50 教师规模对照

[规模对照]（历史看板） 位于原四组表下方。17 项中原 12 个声呐任务单独汇总。光学 S/M/L 的验证集为 Val4082，三行对应的 M4 学生固定为 YOLOX-S seed 11，差值使用声呐 Val6518，分别减 A0 和 M4-S。新记录为 rgbs50_teacher-m、rgbs50_teacher-l、rgbs50_m4-m-s11、rgbs50_m4-l-s11。

## 2026-12-14 · RGBS50

[四组对比]（历史看板） · [光学教师]（历史看板） · [A0]（历史看板）。从 runs/rgbs50-c2kd 和 DataSet/sources/rgbs50/freeze.json 读取 13 项进度。教师 Val4082 单列，学生 Val6518 仅在末轮重载验证后计入 M4−A0。训练页读实时更新步数，曲线按整轮汇总。

## 2026-12-14 · 交互式模型结构图

入口为侧栏「模型结构」、训练详情的同名标签，以及能明确关联记录的对比条目。地址为 `#<编码后的记录 ID>/structure`。例如 [M3]（历史看板）、[A3]（历史看板）、[相机 L]（历史看板）、[历史双路]（历史看板）。切换记录后默认显示训练图。带教师或辅助头的记录可切换推理图。点击模块读说明，支持暂停、放大和静态 SVG 预览。

图表仅表示模块关系。尺寸、光点和移动速度没有量化含义，教师内部结构折叠为单个模块。结构来源按记录区分。

- 147 条从详情中已解析的配置文本读取 model、known_deviations 与 rank_kd 等声明。按启用的头和融合配置决定展示分支。不会执行配置，也不会只凭模板中的 teacher_checkpoint 或未使用的主干判定教师与融合。
- 25 条按本地实现绘制。C²KD 参考 `tools/baselines/marine_debris_c2kd/{model,train}.py`。A0–A4 参考 `tools/baselines/run_uxo_sonar_regime_{shift,aux_kd}.py`。排队和受阻记录展示设计结构，不代表已有训练权重。
- 6 条缺完整配置，按历史记录示意。包括 flyby 两条 c-obj、square-resize 早期中止、camera-first-paired-1800 和 reextracted、RGBS2K 的 camera-teacher。来源为相应状态文件、历史 README 与 run_sonar_kd_followup.py。这里未采用缺配置时概览自动填入的 sonar 字段，不补写未知层数或通道数。

维护位置为 `static/app.js` 的 ModelMap、`static/index.html` 和 `static/style.css`。本次检查 178 条记录的横竖布局、训练和推理分支、356 个动态 SVG 的 XML 结构。离线快照含 178 张训练图和 56 张额外推理图。公网实测导航、轮询、节点、训练与推理切换及导出预览。内置浏览器在公网未返回下载文件，本地预览下载成功。原有后端、训练、评测未变。

## 2026-12-14 · 训练看板与实验对比导航

[训练看板]（历史看板） 默认跟随正在运行的任务。选定单条训练或切换详情标签后，地址固定到该记录。点击「训练看板」恢复跟随。进度环和详情采用同一次详情响应，加载期间先显示概览。队列按排队、阻塞和运行状态切换，历史批次汇总放在下方的「其他批次与历史快照」。整卡负载仅在训练中显示。

[实验对比]（历史看板） 默认显示第一项，支持分组、关键字搜索、前后切换及目录跳转。可直接复制浏览器地址，例见 [C²KD]（历史看板）、[A0–A4]（历史看板）、[Val725 搜索]（历史看板）。已配置对应关系的任务直达所属条目，其他任务打开总目录。分组仅用于查找，保留每个原表的协议、来源和备注。测试集与验证集的用途不变。

维护位置为 `static/index.html`、`static/style.css` 和 `static/app.js`。新增对比项时核对 `category`、`titlesByKey` 和 `relatedLink`。未配置短链接的条目使用编码标题，改名时需保留旧链接映射。分组参数 g 对应 groups 数组下标，新增分组应追加。保留 index.html 内的 regime-register 数据块，供原发布脚本更新。

验收时用概览快照检查 178 条记录 × 4 个标签的地址解析、49 个对比条目的直达及筛选地址，Node 语法检查通过。公网抽查了手机和桌面布局、暂停与继续、跨页返回、刷新还原、旧记录和归档。三个静态文件的公网内容与本地逐字节一致，健康接口保持只读。未变更后端、训练任务或评分逻辑。

## 2026-12-14 · A0–A4本机实时采集

8770后端已核对进程归属并重启，公网中继保持。`aux_kd_probe.py`默认采集本机Ubuntu-22.04/ty，读取`/proc`主训练进程（排除DataLoader子进程）、nvidia-smi、progress/phase/status，每30秒刷新；无进程的旧running显示stopped，失败显示failed，采集失败显示离线快照。原远端采集命令不再用于本批。

页面显示本机GPU/显存/负载、当前组、轮步数、验证帧数和采集时间。`publish_regime_register.py`从local-launch-status.json生成本地说明，避免覆盖为旧阻塞；历史36组按3/9/24批次增加status末轮mAP/AP50，历史曲线未全部接入。A0 seed8训练末态来自5090、本机补验证，不能称15组同卡。入口：[A批次]（历史看板） · [历史对比]（历史看板）。

## 2026-12-06 · Core420 合并集续训

运行与排队区显示「Core420 · 2,074 张合并续训」。读取 5090 的实际迭代、损失曲线、Core420 第 550 步初始权重说明和第 10,350 步 Val725 actual raw。[训练入口]（历史看板） · [验证结果]（历史看板）

## 2026-12-05 · 1,654 张纯声呐 A 同成员框对照

两组在同一 RTX 5090 D v2 依次训练，按实际日志显示累计 10,350 步和第 50 轮 Val725 actual raw。两组各完成 50 轮和 10,350 步，公网末轮分数与归档预测复算一致。[Core210 验证]（历史看板） · [Core420 验证]（历史看板）

## 2026-12-05 · Core420 初始声呐模型

侧栏历史训练可打开 Core420。详情显示 Linux RTX 5060 的 550 次优化更新、41 条训练曲线记录和 Val725 第 550 步 actual raw。状态和曲线在 Linux 训练期间持续写入，公网看板在训练完成后已核对曲线和验证分数。[训练过程]（历史看板） · [验证结果]（历史看板） · [上线核验](../runs/sonar-core420/dashboard-verification.json)

## 2026-12-05 · 补齐实验、稳定对比页和 Windows 自启动

首页从 Train2077 的既有采集快照读取本机训练进度。「实验对比」新增 27 个表，包括 Train2077 的原生矩形及 5090 polar2、旧 Train2091 五种子与硬损失分项、Train382 标签和复标、Train2655 与 RGBS2K 等。新增表逐组展示成绩、变化项、固定设置与评测口径。首表并列两版的训练成员与框、起点、教师、成图与评测框、硬损失、预算与设备。数据入口为 [research_results.py](research_results.py)，读取原有汇总 JSON，每一对只用对应协议和 seed 的已验收端点。历史对比和旧工具结果仍有原入口。

没有直达地址时，原代码在每次轮询都可能重新选择默认训练；「实验对比」没有训练详情，因此满足原回退条件，被切回训练页。现在仅在初次加载且未选页时选默认页。对比表逐区块更新，保留阅读位置及表格的横向滚动。页首可按实验名称定位。窄屏进入对比页时折叠历史训练列表，仍可手动展开。

Windows 计划任务 `UXO Training Dashboard` 在账户登录时运行 [start-at-logon.ps1](start-at-logon.ps1)，启动回环只读服务并检查健康，再启动原有公网 SSH 中继。已在本机服务停止的状态手动触发任务，计划任务返回 0，新的服务进程和公网均通过健康与 overview 检查。此任务使用当前 Windows 用户的 Python、SSH 与 WSL 环境，不需要管理员权限。管理命令如下。

```powershell
Start-ScheduledTask -TaskName 'UXO Training Dashboard'
Get-ScheduledTaskInfo -TaskName 'UXO Training Dashboard'
Disable-ScheduledTask -TaskName 'UXO Training Dashboard'
```

[公网实验对比]（历史看板） · [本机实验对比](http://127.0.0.1:8770/#comparisons)

## 2026-11-29 · Train2655 组合队列与 Val885 对照

首页显示九个组合的完成数、正在训练的组和实时轮次。实验对比页按声呐镜像训练和声呐原图训练分块，各块按 seed 展示同训练设置下的模型差值。镜像块基线是 A＋镜像，原图块基线是原 A。进行中的验证点单独列轮次，只有达到 50 轮、16,600 步并与落盘评分一致才显示末轮和差值。融合教师、双端后融合和先前 Test885 各有独立结果。5090 每分钟采集一次。 [训练看板]（历史看板） · [组合对比]（历史看板）

## 2026-11-29 · Train2655 A/B 与冻结声呐 Test885

首页接入 5090 的纯声呐 A 和同模态 KD B。实验对比页首屏展示原冻结 Test885 的 T/A/B/C，A/B 落盘后更新三项学生 mAP 差值。 [A 纯声呐]（历史看板） · [B 普通声呐 KD]（历史看板） · [四组 Test885]（历史看板）

## 2026-11-29 · Train2655 声呐教师 T 与 CMOLD 学生 C

首页接入同一台 5090 上的两组实时训练。卡片显示轮次、进度、Val885 mAP 及按最近训练速度换算的预计结束时间（北京时间）。验证详情读取各自的 actual raw 结果。两条直达路径、本机和公网 API 均已核对，33 项监控检查通过。 [T 声呐教师]（历史看板） · [C 蒸馏学生]（历史看板）

## 2026-11-27 · 运行队列与近期实验整理

首页默认打开 Train4787 的 CMOLD 多候选 B 组，读取本地训练日志、迭代和 Val445 actual raw。纯声呐 A 组在通过预检后显示「排队中」，开始训练后使用自己的实时进度。完成和停止记录进入历史列表。侧栏默认显示近期 16 条，搜索覆盖全部历史，旧直达链接继续可用。

实验对比页新增同卡 CMOLD 逐轮 Val445、相机覆盖与帧数 D622/Test973、Train1800 配对抽帧、Val1045 标注预算与分支消融、历史 Top-1 Val445/Test608。相机覆盖 B/C/D 核对了 5090 的第 50 轮完成状态和既有评测样本数，保留 [远端指标摘录](recent-camera-coverage.json)。本机服务与既有公网中继已恢复。 [看板首页]（历史看板） · [实验对比]（历史看板）

## 2026-11-24 Train1936 半量 A/B

首页接入半量 A、B 的实时训练。实验对比页按相同更新步数并列 Train1936、Train3872 的 pooled mAP 和 B−A。 [半量 A]（历史看板） · [半量 B]（历史看板） · [实验对比]（历史看板）

## 2026-11-24 同 5090 A/B 并行续训

首页新增同卡续训 A、B 两组，读取各自的远端训练状态、累计步数、损失与 Val1045。实验对比页按第 10、20、30、40、50 轮展示 pooled mAP、AP50、AP75 和 B−A；第 10 轮来自前缀训练存档，后续轮次随验证产物更新。看板通过现有 SSH/WSL 链路采集，远端训练进程继续运行。 [A 组]（历史看板） · [B 组]（历史看板） · [逐轮对照]（历史看板）

## 2026-11-24 新划分 A/B 与 camera-M 教师

首页新增 `recording_a`（本地 5060 Ti）、`recording_b` 和 `recording_teacher`（5090 D v2）三张卡片。实验对比页的「新划分 · 同条件 A/B（Val1045）」显示 A/B/教师三行、逐类 AP、A→B 差值和 GPU 异质性边界；教师行是相机模态，不作为声呐第三名。A/B/教师均已完成。独立 Val/Test 指标通过 `overview.repartition_results` 读取 `runs/recording-repartition-5890/evaluation/{val,test}-{a,b}/metrics.json`；A/B Test 结果同时存在后显示「新划分 · 冻结后 Test973」。Val1045 B−A mAP +1.52 pp，Test973 B−A mAP −2.21 pp，页面不把监测数冒充测试数，也不把差值写成纯 KD 效应。32 项监控测试通过；公网 API 已核对 A/B Test 数值。 [新划分运行入口](../runs/recording-repartition-5890/README.md)

## 2026-11-23 B/C 相机到声呐 KD

首页同时显示本地 5060 Ti 的 B 组和 5090 D v2 的 C 组。两组显示累计更新、两项 KD loss、Val445 actual raw 和最新日志。监控通过现有 5090 SSH 读取元数据，Windows 可使用其账户目录中受 ACL 保护的工作站密钥，WSL SSH 可作为无本机密钥时的默认途径。 [B 组]（历史看板） · [C 组]（历史看板）

核验时，本地和公网 API 均返回两组运行及实际步数。公网浏览器验证两个直达链接、同页卡片和两条 KD 损失曲线，B 第 10 轮 Val445 mAP 45.61% 已显示。31 项监控检查通过。

## 2026-11-20 纯声呐 Test608

第 1 组首页卡片并列 Val445 和 Test608 mAP。实验对比页读取第 50 轮 actual raw 的已存档指标，按论文基线表列出逐类 AP 及 CMOLD、CMHD 无蒸馏结果。已核对公网卡片、对比表、390 px 横向滚动和验证页入口。 [公网实验对比]（历史看板）

## 2026-11-20 实验对比独立页

侧栏的「实验对比」集中展示相机 M 与 CMOLD、纯声呐基线与论文、纯相机 S/M/L 三组表。相机 M 表采用与 `paper/baseline.md` 相同的逐类列顺序。各运行的验证页展示本次 Val 记录，并提供进入对比页的入口。[公网实验对比]（历史看板） · [桌面、移动布局及页面切换核验](../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-20 相机 YOLOX-M 可用基线

首页相机 YOLOX-M 卡片标为「可用基线」，显示 Val445 和 Test608 mAP。当前对比指标采用冻结的第 50 轮 actual raw 复算，历史训练曲线使用 Val535。[实验对比页]（历史看板） · [初次上线核验](../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-20 第 2 组 · 纯相机 S/M/L

首页新增本地 5060 Ti 相机 S 和远端 5090 相机 L 的实时卡片。对比页的 M 从冻结的 Val445 复算文件读取，S/L 在第 50 轮 actual raw 完成后入表。M 的原训练详情保留 Val535。各远端运行各用独立缓存。[相机 S]（历史看板） · [相机 L]（历史看板） · [公网核验](../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-20 第 1 组 · 纯声呐 YOLOX-S 基线

首页默认打开 5090 上的 `sonar_s_baseline_4787`，显示 4,787 Train / Val445、599 步/轮、50 轮。相机教师继续在首页，旧 4,201 Train 单声呐基线可在历史查看。声呐验证页按轮次展示 Val445，末轮 actual raw 和 CMOLD、CMHD 论文参考在对比页并列。[公网看板]（历史看板） · [核验](../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-20 当前相机教师

首页显示燃烧弹双端配对扩充的 4,787 Train / 535 Val，相机 YOLOX-M，599 步/轮、29,950 步。4,661 版继续在历史列表可查。[本机和公网核验](../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-19 燃烧弹扫拍补帧相机教师

公网首页「相机教师 · 燃烧弹扫拍补帧」显示 `cmhd50_camera_grenade_sweep_fill`，4,490 Train / 535 Val、50 轮、28,100 步。全量补帧版、场景分层抽样版和 A/B 组保留在历史。[公网核验](../ARTIFACTS.md#workflow-local-artifacts)

远端标准库探测源码先以 zlib/base64 压缩，再经既有 SSH/WSL 命令执行，避免 Windows 命令行长度上限。只读采集范围不变。

## 2026-11-19 场景分层抽样版

公网首页「相机教师 · 场景分层」显示 `cmhd50_camera_scene_stratified`，1,995 train / 249 val、50 轮、12,500 步。验证页读取运行已生成的逐场景结果和最低场景 AP。轻量增广 B 组保存在历史列表。[公网核验](../ARTIFACTS.md#workflow-local-artifacts)

## 2026-11-18 当前相机教师更新

当日首页「相机教师 · B 组轻量增广」对应 `cmhd50_camera_light_affine`，50 轮、26,300 步，使用 4,201 train / 535 val。配方页显示实际增广参数。A 组以「相机 M · A 组 · 无增广 · 50 轮」保留在历史。[公网核验](../ARTIFACTS.md#workflow-local-artifacts)

# UXO 训练监控

打开 <http://127.0.0.1:8770/>。本机 Python 标准库服务，无需安装前端依赖。

在 workflow 根目录启动：

```powershell
& .\dashboard\start.ps1
```

脚本在隐藏进程启动服务并检查 `/api/health`，日志为 `monitor.stdout.log`、`monitor.stderr.log`，PID 写入 `server.pid`。端口已占用时不会结束已有进程。服务仅监听 `127.0.0.1`；关闭网页不影响训练。此脚本不会设置开机自启。

前台调试可用 `python -B dashboard/server.py`；`--no-remote` 可关闭远端采集，`--port` 可更换端口。重启前需核实 `server.pid` 对应进程的命令行为本 dashboard 的 `server.py`，只停止该服务。

## 页面组织

- 首页显示 5090 上的相机 YOLOX-M、单声呐 YOLOX-S、相机 YOLOX-L，以及 5060 Ti 上的相机 YOLOX-S。各卡片显示进度、ETA、最新 val、整卡 GPU 占用和采集时间。首页默认打开第 1 组纯声呐详情。
- 训练过程：累计更新、loss 分量、学习率与每步耗时；支持最近 10 epoch / 全部训练、对数纵轴。曲线保留最多 700 个原始采样点，不平滑。
- 验证结果：切换已有 epoch，分列 pooled、逐类和逐录音指标，保留原始 JSON 路径。
- 数据与配方：实际配置、划分规模、seed、初始化 hash、日程及完整配置文本。
- 运行日志：最近 36 行，可关闭跟随底部。历史尝试按开始时间倒序、按北京时间日期分组，每条显示记录编号与时分秒；详情保留完整路径、时间及已完成/已停止状态。可按日期、名称或编号搜索。编号在当前已发现历史中按时间顺序生成，不随搜索过滤变化。同秒启动的并行任务按路径确定顺序；编号用于区分记录。

“暂停刷新”只暂停当前网页更新，后台采集继续。恢复后会读取最新快照。

## 数据源与状态语义

本地每次采集结束后等待 5 秒，远端等待 60 秒；两路独立运行，SSH 单次最多 24 秒，HTTP 请求不等待 SSH。

| 数据源 | 位置 |
|---|---|
| 本地相机 S | `runs/camera_scale_4787/s/` |
| 远端相机 L | 5090 工位 WSL 的 `/root/wzl/camera_scale_4787/runs/camera_scale_4787/l/` |
| 远端纯声呐基线 | 5090 工位 WSL 的 `/root/wzl/sonar_s_baseline_4787/runs/sonar_s_baseline_4787/` |
| 远端教师 | 5090 工位 WSL 的 `/root/wzl/cmhd50_camera_grenade_paired_4787/runs/cmhd50_camera_grenade_paired_4787/` |
| 旧本地学生 | 历史列表中的 `runs/compact_sonar_s_student/` |
| 本地历史 | `runs/**/train/status.json`，每约 60 秒发现一次 |
| 原界面只读快照 | `legacy_snapshot/` |

远端使用项目内只读 SSH 配置 `tools/maintenance/ssh-5090.conf`（端口 22、Windows 工作站密钥），见 `monitor.py`；不再依赖 WSL 自带 SSH。每组当前快照使用各自的 `cache/remote-<运行名>.json`。重启和断线期间标注连接状态。

预算取各次冻结记录。当前教师和纯声呐基线各为 599 步/轮、50 轮。进度取最后一条训练 scalar 的真实 `iter`。完成状态与最后采样位置分别展示。

采集超过 75 秒未更新视为离线；活跃训练日志超过 180 秒未更新显示“日志暂未更新”，可能在验证、保存或停止，需查看日志确认。两种状态都停止显示 ETA。ETA 只用最近 30 条 step time 中位数估算剩余训练迭代，不包含后续验证/保存和其他开销。GPU 数字来自整卡 `nvidia-smi`，不是该训练进程的专属占用。

显示 `monitor_val_actual_raw_epoch*/metrics.json` 和运行声明的最终轮次 `val_actual_raw_epoch{epochs}/metrics.json`。训练中监测与最终 actual raw 分开展示。逐录音 AP 与 pooled AP 分列。

## 只读范围与检查

仅读取现有 status、freeze、配置文本、scalar、日志和已有 val JSON。配置通过 AST 读取字面量，不执行配置代码；不加载模型、权重、图像或 test，不触发评价。API 仅有 GET `/api/overview`、`/api/run?id=...`、`/api/health`，没有训练控制端点。

```powershell
python -B -m unittest discover -s dashboard -p test_monitor.py
```

23 项单元检查覆盖进度预算、零值、断线/陈旧、完成/停止、非有限数、部分 JSON 行、采样端点、配置不执行、raw val 筛选、缓存重启、时间来源/时区和历史排序。浏览器核验和原文件 hash 记录见 `../复现/training-dashboard/dashboard-redesign.md`、`legacy-integrity.json`。

历史开始时间优先使用 `training_started_at`，旧记录回退到 MMEngine 时间目录（当前机器均为北京时间），不以文件复制时间排序。无明确结束字段时显示最后日志时间，缺时间的记录置底并保持未记录。

## 原项目旧训练历史

已只读导入 62 条旧训练启动记录，另有 workflow 的 8 条历史，总计 70 条。旧记录分布为本地 17 条、5090 45 条，日期覆盖 2026-10-31 至 2026-11-09；62 条包含 smoke/pilot、失败或中断尝试，不能称为 62 次完整训练。

运行 `python -B dashboard/import_history.py` 可重新扫描已登记的原项目/本地 WSL/5090 work_dirs，读取训练 scalar、配置及已有文本日志，落盘为 `cache/legacy-history.json`；监控每约 60 秒重读该快照。远端请求失败时不替换原快照。每个 MMEngine 时间目录独立保留，只有同源主机、同实验名、同 session 且 scalar hash 相同的镜像合并（本次 2 对）。旧 merged dashboard 的 devices.json 明确标为 5090 的两个镜像归入远端来源。

旧目录不要求 `train/status.json`，但须有带 loss/iter 的训练 scalar；纯评价目录不纳入。旧运行标为“状态未核实”，保留已记录 epoch、原名、来源路径及配置，不按最后 epoch 猜测完成。旧 val/val_id、blob/all、raw/EMA 指标未自动混入当前结果表。导入清单见 `legacy-history-inventory.json`。

## 华为云入口

2026-11-18，云主机迁至华为云 `dashboard.example.invalid`。本机 `start-public.ps1` 使用 SSH 别名 `huawei-vps`，把本机 `127.0.0.1:8770` 中继到云端 `127.0.0.1:18770`，由独立的 [Nginx 配置](../ARTIFACTS.md#workflow-local-artifacts) 监听 TCP 8420。云端配置位于 `/www/server/panel/vhost/nginx/uxo-training-dashboard.conf`。

[公网看板]（历史看板） 已恢复，首页、健康检查、训练总览和 `app.js` 均通过公网验证，5090 工位单独访问公网健康检查也通过。[Tailscale 看板](http://huawei-vps.tail594e2f.ts.net:8420/) 可作为备用入口。应用使用只读接口，需要本机看板和 SSH 中继保持运行。

2026-11-19 更新看板时，原 Tailscale SSH 中继出现 HTTP 504。中继现通过公网 IP 连接相同的云主机，仍按已信任的 SSH 主机名校验密钥。重新核验公网首页、健康检查、overview、训练详情和 `app.js` 均返回 200。

## 阿里云部署历史

用户授权后部署到 **http://dashboard-legacy.example.invalid:8420/**，使用阿里云原有 UFW 已放行且空闲的 8420。公网与本机显示同一份监控，2 条当前训练和 70 条历史已验证。此入口没有应用登录验证，获得地址者可读取页面、配置和日志；无训练控制端点。

链路：阿里云现有 frps → Archlinux 的独立 frpc → Archlinux 127.0.0.1:18770 → 本机 SSH 反向转发 → 本机 127.0.0.1:8770。未修改原 frpc-bili、nginx、云防火墙、原项目或训练服务。

当时的本机启动顺序为 `& .\dashboard\start.ps1` 和 `& .\dashboard\start-public.ps1`。公网转发的隐藏 Python 进程运行 `public_tunnel.py`，SSH 断开每 5 秒重连，PID 在 public-tunnel.pid、日志 public-tunnel.*.log。该次部署使用手动启动。当前登录任务见本页顶部。本机关机、休眠或监控服务停止时，公网无法继续读取实时数据。

Archlinux 已启用独立 user 服务 `uxo-training-public.service`，配置 `~/.frp/uxo-training.toml`（0600），程序复用原 `~/.frp/frpc`。配置沿用原认证连接信息，但只增加 uxo-training-monitor / 8420；凭据未写入本项目。可通过既有 `ssh archlinux` 查看 `systemctl --user status uxo-training-public.service`，停止仅此公网入口用 `systemctl --user disable --now uxo-training-public.service`，不会停止训练或本地监控。

部署核验记录：public-deployment.json。对公网 IP 直连（禁用代理）检查 health、overview、HTML、JS、CSS 均返回 200。

用户要求后，历史列表默认隐藏明确标为 stopped 的尝试（包括本地迁出尝试），当前 70 条存档中显示 67 条；原文件、详情数据和时间顺序编号保留。状态未核实的旧运行继续显示，不能当作已停止过滤。

## 旧工具已有实验结果

入口 [旧工具实验结果]（历史看板），也可点左侧同名按钮。恢复原 `tools/dashboard/data/arms.json` 的 8 条实验汇总与 `teachers.json` 的 18 条教师对比结果；另只读采集本地/5090 的 69 份 `ap_summary*.json`（758 行指标，按来源文件计数，包含副本）。旧汇总与单个评测文件分别显示，不用汇总替代原始证据。来源路径、hash、原结果 JSON 均保留；搜索实验名/划分可筛选归档。

历史列表显示关联评测数量，29 条启动记录已关联 run 目录产物；在该运行的“验证结果”展开查看。关联到 run 不代表对应某次重启，也不推断其完成状态。`val`、`val_id`、train 自评、GT `all/blob`、分支、level 和原 AR 名称分别保留。目录名提供的 split/EMA 只为历史标签；未重验 raw/EMA，不进入当前 actual raw 表。泛 AR 的 maxDets 未知就显示未记。旧表错误的“val_id 最接近文献帧级口径”已在新版显示更正，原文件保持。

手动恢复更多已有结果：`python -B dashboard/import_legacy_results.py`；写入 `cache/legacy-results.json` 与 `legacy-results-inventory.json`。远端失败不替换缓存。新只读 API `/api/legacy-results`；重新采集后重载页面和等待历史采集刷新。原目录只读；不加载模型、图片、标注或预测，不运行评价，明确 test 目录被排除。26 项 Python检查通过，另检查 app.js / legacy.js 语法；实际浏览器验证公网汇总、搜索与 run 关联评测。此前“旧验证尚未接入”的描述由此条更新。

## 2026-12-14 声呐分档队列与历史记录

[公网实验对比]（历史看板） 已核验。Train1445 / Val1531 历史登记 36 条（初始 3、第一阶段含零权重对照 9、第二阶段 24），仅列出运行元数据。10:10 北京时间快照中，A0 seed8 第 50 轮 9050 步后日志报 CUDA out of memory，队列 failed，0/15 完成，14 组阻塞。未重启训练。旧公网后端显示带时间的页面快照，8771 预览支持实时采集。核验记录见 runs/uxo-sonar-regime-aux-kd/dashboard-verification.json。
## 2026-12-14 · UXO C²KD 本机队列

首页读取共享光学教师和 A0/M1/M3 三种子的批次进度与逐轮损失，对比页按种子展示末轮声呐 Val1531 mAP 和 M3−A0。训练状态由本机 WSL 落盘，评分来自重新加载末轮 raw 权重后的 COCOeval。光学教师使用 Train 内留录音诊断。[运行](../runs/uxo-c2kd-sonar-regime/README.md) · [公网首页]（历史看板） · [公网对比]（历史看板）

