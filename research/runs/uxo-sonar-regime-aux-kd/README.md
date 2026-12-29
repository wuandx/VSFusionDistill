# 声呐分档 A0–A4 先导训练

## 2026-12-14 · Seed 8 末轮核验

五组各 50 轮及 Val1531 复算完成，A3−A1 为 −2.2074 点。见[诊断和证据](../../experiment/archive/sonar-regime-aux-kd-seed8/README.md)。核验时队列已进入 A0 seed 9，未更改原协议。下方启动验收为历史快照。

## 2026-12-14 本机接续（当前入口，取代下方远端操作建议）

10:28已验收A0 seed8：Val1531 mAP=27.381070%、AP50=46.597900%，1531帧全部处理，raw SHA未变。队列随后自动进入A1 seed8，本机首步loss93.655769，10:29核验第2轮/362步；公网采集显示真实进程、GPU76%、显存8224MiB、完成1/15。证据：[本次启动核验](local-start-verification.json)、`a1-seed8/first-update.json`、`a1-seed8/progress.json`。这些是本次核验时读数，之后请查实时API。旧8771预览已安全关闭，公网使用更新后的8770。

WSL已恢复可访问：Ubuntu-22.04 / ty，复用`/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python`，RTX5060 Ti 16GB。使用[本机入口](../../tools/baselines/run_uxo_sonar_regime_aux_kd_local.sh)，flock防止重复队列；Windows调用`wsl.exe -d Ubuntu-22.04 -- python3 /mnt/d/agent_workspace/水下/声呐目标检测_workflow/tools/maintenance/launch_uxo_aux_local.py`可在确认已退出且完成失败审查后接续，不重启旧阶段2或远端训练。

原远端A0 seed8在末轮raw导出后、Val加载pin-memory线程失败（CUDA OOM）。已只读取回完整日志、last_full、raw与缓存，核对5960个输入文件SHA/大小、epoch50/9050、optimizer存在、history50条、raw与full模型逐tensor一致。旧checkpoint无RNG，只用于末态验证，无额外SGD。详见[本机迁移审计](local-migration-audit.json)与[a0来源](a0-seed8/recovery-origin.json)。A0训练仍来自5090；其余14组本机同卡，不能宣称15组全同卡。

本机[闸门](local-gates.json)已通过。验证保持batch16，workers0/pin_memory=false，原score/NMS/maxDets与COCOeval不变；Train的batch4/1诊断差0.0102901，不声称更换batch数值等价。两次额外诊断停止证据保留在`recoveries/local-batch-check-20261214/`，未进行Val或SGD。原失败、恢复与远端日志继续保留。新训练checkpoint保存torch/CUDA/Python/NumPy RNG。

实时采集为[公网看板]（历史看板），每30秒调用本机WSL `/proc`+nvidia-smi+progress/phase。验证时`phase.json`记录已处理帧数；没有进程时显示stopped/failed，不以9050步认定完成。最终必须有status、raw SHA、Val指标与辅助删除一致性。看板历史36条按3/9/24分批展示末轮mAP/AP50，历史曲线未全部接入。训练失败即停，不自动更换seed或配方，不读Test。

## 中断与恢复（2026-12-14）

用户指出未运行后，现场确认真实进程消失，JSON仍残留running。WSL VM已重启，主计划任务退出码1，确切触发原因未知。完整checkpoint停在第10轮/1,810步，已验证模型与optimizer后同配置恢复；09:54的新progress为第12轮/2,172步。恢复前状态和SHA留在`recoveries/20261214-0951/`。

实时查看以[进程检查器](../../tools/maintenance/uxo_aux_liveness.py)和`deploy_uxo_sonar_regime_aux_kd.py status`为准，含effective_status、真实PID和progress是否属于当前进程。新增最多3次的硬中断恢复检查：无进程+旧running才恢复，数值/闸门失败不恢复，完成或明确停止后停用。避免把一次启动成功或旧JSON当作始终持续运行。

## 启动历史

**已进入正式训练：A0 seed8首个optimizer update已落盘**，loss=93.384239；新teacher ROI缓存检查与全部已实现训练前闸门通过。此前的cache/gates任务不是15臂正式训练结果；正式运行证据为每臂first-update.json，验证分数以末轮status为准。

最新已核验进度：A0 seed8第1轮完成，181/9,050步，检测loss均值9.66790，该轮97.5秒。按此速度外推15×50轮约20.3小时，含辅助分支与末轮验证后可能更长；此前按5060 Ti旧runner估算的6.8小时下界不代表本批实际速度。队列72小时执行上限覆盖当前估算，不根据训练loss选方法。

上段是启动时外推，后续稳定轮曾达17–20秒，20小时估算已不可靠，不作为当前承诺。

2026-12-14，用户已授权开始。A0–A4×seed8/9/10，15次，按seed优先、同一5090 D v2串行；每次50轮/9,050更新。设计见[执行登记](../../experiment/plans/uxo-sonar-regime-aux-kd.md)，上游审查见[修订计划](../../experiment/plans/声光蒸馏与融合实验方案-声呐分档审查修订-20261214.md)。

远端独立目录`/root/wzl/uxo-sonar-regime-aux-kd-20261214`，持久任务`UXOSonarRegimeAuxKD20261214`。先新建Train ROI teacher缓存、执行闸门，再自动训练。任一步失败即停止队列，不自动换seed。测试文件未上传。

原始执行位置：远端`runs/uxo-sonar-regime-aux-kd/`。本地通过`python tools/maintenance/deploy_uxo_sonar_regime_aux_kd.py collect`回收JSON/日志，权重继续保存在远端。`status`命令实时读取远端，`queue-state.json`是回收时快照，不能用旧快照代替实时状态。

关键文件：`teacher-roi-cache-report.json`、`gates.json`、`queue-state.json`、`logs/`、每臂`first-update.json`/`progress.json`/`resolved-config.json`/`status.json`。完成臂另存末轮raw、恢复点与Val1531原始预测；最终权重实际删除辅助头且验证输出不变。

边界：发布配对作为探索性代理，无共享实例ID认证；A4为同类跨录音置换，未匹配相机质量。主端点A3−A1的pooled Val1531 mAP@[.5:.95]，沿预登记探索与停止条件，不把途中低loss称为涨分。

部署检查：5,966个输入文件逐个SHA/大小核对。原研究目录只读。首次创建任务时旧模板任务已不存在，未创建训练任务或运行SGD；随后使用当前远端账号创建独立S4U持久任务，避免SSH断开导致训练退出。所有旧实验未重启。

## 2026-12-14 声呐分档队列与历史记录

[公网实验对比]（历史看板） 已核验。Train1445 / Val1531 历史登记 36 条（初始 3、第一阶段含零权重对照 9、第二阶段 24），仅列出运行元数据。10:10 北京时间快照中，A0 seed8 第 50 轮 9050 步后日志报 CUDA out of memory，队列 failed，0/15 完成，14 组阻塞。未重启训练。旧公网后端显示带时间的页面快照，8771 预览支持实时采集。核验记录见 runs/uxo-sonar-regime-aux-kd/dashboard-verification.json。
