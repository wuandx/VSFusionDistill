# 声呐分档 A0–A4：执行登记

## 2026-12-14 本机迁移补充登记（任何本机Val读数前）

用户明确要求本机RTX5060 Ti、WSL Ubuntu-22.04，禁止改用5090。当前WSL可访问，用户ty，复用/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python，torch2.7.1+cu128/MMCV2.1.0/MMDetection3.3.0。原研究代码只读导入，PYTHONDONTWRITEBYTECODE=1。

目的：接续失败队列并保留有效SGD末态；唯一资源修改为验证workers4→0、pin_memory true→false，并在训练后释放优化器、输出探针及CUDA缓存。训练batch8、50轮/9050更新、所有损失/种子/清单/后处理和pooled COCOeval保持。失败完整堆栈定位在末轮raw导出后的Val DataLoader pin-memory线程，报告CUDA OOM；不将异步错误堆栈升级为唯一根因。

A0 seed8从5090取回last_full/raw/原始日志，检查epoch50/9050、optimizer、history、cache哈希、模型逐tensor相等和有限性，合格则只补Val1531。旧checkpoint未保存RNG，不用于额外SGD恢复。其训练设备仍为5090，不能宣称15组全同卡；A0相关比较受设备混杂限制，A1–A4及主要A3−A1在本机同卡。其余14组本机串行；新checkpoint保存torch/CUDA/Python/NumPy随机状态。未按分数改变组或seed。

验证口径检查：本机Train诊断batch4与batch1输出最大差0.0102901，不能声称改batch输出等价；两次新增诊断停止均保留日志，未运行Val。最终保留原验证batch16，仅关闭pin_memory和workers，不再改batch以免额外数值差。原先拟用batch4的建议撤回。判定仍为原定末轮Val1531指标；任何非有限、初值/梯度/确定性闸门不通过、权重/数据指纹不一致或非零退出即停止。没有实际进程时看板必须为stopped/failed，禁止单信JSON running。不读取Test。迁移审计与本机闸门存runs/uxo-sonar-regime-aux-kd/。

2026-12-14，用户明确指示“开始训练”。本次授权首批A0–A4×seed8/9/10，共15次；不自动扩展B/J或确认种子。设计和统计判据沿[独立修订计划](声光蒸馏与融合实验方案-声呐分档审查修订-20261214.md)第8–10节。

## 执行前冻结

- Train1445/Val1531，指定recording-pairs-sonar-regime-20261212；不读取test清单、COCO、图像。
- 每臂50轮/9,050步、batch8；YOLOX-S、640、原检测硬损失、SGD/余弦及镜像规则沿修订计划。末轮actual raw为评分权重。
- 五组含义：A0无辅助；A1标签辅助；A2辅助标签+主分类ROI KD；A3同一KD转辅助；A4同类跨录音置换教师。T=2、β=.25、λ=.5，无objectness KD。
- 初值主模型共享；辅助头用fork_rng单独初始化，A1–A4共享初值且不改变后续学生随机数。
- 36个固定双线性采样点实现3×3、sampling_ratio=2、aligned=True的RoIAlign后均值。与torchvision CPU参考比对，并在严格确定性模式验证CUDA反向重复。不是网格近似池化或改变ROI定义。
- 发布双端唯一同类框作为探索性代理，未独立核实shared instance ID。G1只登记样本/录音互斥、发布框同类与代理范围，不升级为正式实例对应已认证。人工51对身份复核本次未完成，正式实例因果结论继续暂停。
- 置换按类别的录音循环、各录音帧序对应，保留teacher目标集合，一对一无自配；**没有相机质量匹配**。A4只能检验这一跨录音置换，不能表述已排除背景/姿态/质量差异。

## 本机环境阻塞与执行设备变更

本机WSL启动返回Wsl/E_ACCESSDENIED；Windows原生Python未安装torch/mmdet。已核实既有5090-training主机AMHS可连接，其RTX5090 D v2空闲；现成环境PyTorch2.7.1+cu128、MMCV2.1.0、MMDetection3.3.0。

首批15臂全部改为同台5090串行；远端新目录`/root/wzl/uxo-sonar-regime-aux-kd-20261214`，复用既有只读aodet源码与venv。此设备变更在任何A验证分数查看前登记；当前A不得与本机5060 Ti的历史阶段2绝对分数作单变量因果比较。五组内部同设备、同配方。

## 启动闸门

先在Train生成新ROI教师缓存，不覆盖旧ranked缓存；若读出准确率<90%则停止整队列并留失败。检查教师/COCO-S/清单指纹、样本及录音互斥、3类映射、置换双射、所有初值、前向相等、A2/A3梯度路径与辅助删除一致性、ROI参考数值和严格确定性反向。G2失败不看Val换读出追分。

队列只有cache/gates成功才执行SGD；每臂记录first-update.json、progress、resolved-config、5轮一次可恢复checkpoint、末轮raw、Val1531预测与指标。失败即停，不自动重换seed。按seed优先顺序A0→A1→A2→A3→A4。

主比较A3−A1、pooled Val1531 mAP@[.5:.95]。三种子探索门槛为均差≥1点、至少2/3正，完整路线还需A3均值高于A0/A2/A4；不按中途分数删组、不选最佳epoch。正式确认和组簇统计沿修订计划，不自动新增计算。

## 执行状态

2026-12-14补记：用户反馈停跑后确认进程退出且状态JSON滞留running；WSL VM有重启证据，触发原因未知。已验证第10轮/1,810步完整状态，按同配置续跑，恢复后第11/12轮新日志与真实进程已核实。增加进程检查及最多3次硬中断恢复；明确failed或数值/闸门失败不自动重试。恢复前证据保存于runs对应recoveries目录，不改原始失败/损失记录。

**正式训练已开始。** 远端日志和`a0-seed8/first-update.json`确认A0 seed8已完成首个optimizer update，loss=93.384239（仅接线/数值记录，不是验证成绩）；首步后张量SHA为`a2c9efd102b4737e8545c14ad45b4bf91ded0b3ba27a0880058eb00560d3ffe8`。五组按既定队列自动续跑，不需要再次启动。

新教师ROI缓存1,445/1,445，训练内读出准确率100%，SHA=`b4c9133af5b9cde9fe56159695d75013465a548eb69627d616ee23eef1c55399`。教师首尾SHA一致。同seed五组基础初值与raw检测输出完全一致，四组辅助初值一致；A3/A4 KD不直接更新主头，A2更新主分类分支。固定比率ROI读出与torchvision CPU参考相符，CUDA反向逐位一致，A3两步SGD重跑末态逐位一致。详见[闸门留证](../../runs/uxo-sonar-regime-aux-kd/gates.json)。

首批使用独立远端任务持久运行；详细状态与收集方式见[运行入口](../../runs/uxo-sonar-regime-aux-kd/README.md)。教师训练内100%不能解释为Val或Test100%，当前尚无A批次验证结果。
