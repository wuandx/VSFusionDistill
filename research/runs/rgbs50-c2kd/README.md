## 2026-12-15 · 自动恢复与内存保护

Windows 登录时由启动目录中的 RGBS50-queue-guard.lnk 启动 [guard.py](../../tools/baselines/rgbs50/guard.py)。守护程序每 15 秒读取 WSL 服务及队列，guard.json 记录状态，guard.log 保留历史。只有本机登录用户会话中生效。全部完成后退出并删除本次启动项。手动暂停自动恢复时先在本目录创建 guard.pause，再等 guard.json 的 mode 变为 paused。暂停守护不会停止正在运行的训练。移除该标记即可重新监测。

服务退出且队列仍在运行，或遇可识别的 CUDA、内存瞬时错误时，先等至少 20 秒并确认 Windows 提交余量至少 4 GiB。按完整轮从 last.pt 恢复模型、优化器、历史和随机状态。未完成轮会重算。没有任何完整轮的任务从初始化开始。已有轮记录却缺失断点、校验失败、非有限损失等需检查。无新增完整轮时最多连续尝试 5 次，重试间隔逐步延长。达到上限后先排查原因。运行中无响应的进程不自动强杀。

内存保护只针对本实验。服务 MemoryHigh 为 5 GiB 的软限制，Windows 提交余量低于 6 GiB 时最多每 90 秒请求回收训练组 512 MiB 文件缓存，低于 2 GiB 时训练在批次检查点等待，恢复到 4 GiB 后继续。守护状态超过 90 秒自动解除等待。配置中 workers=4 为原上限，实际启用 2 个进程，每个只预取 1 批。batch=8 和实验顺序不变。系统自动管理分页文件，未调整全局 WSL 配置。

## 2026-12-14 新增教师规模对照

原 seed 11 的四组验证完成后，按 teacher-M → M4-M-s11 → teacher-L → M4-L-s11 运行，随后为原 seed 23 和 37。教师均 seed 0。两项新增学生完成时更新 scale-comparison.json。M4-s11 对应 S 教师。恢复仍用下方同一命令。CPU 联调入口为 tools/baselines 下的 python -m rgbs50.test_scale，依赖已生成的 init 目录。模拟训练结果不作真实成绩。

## 2026-12-14 末轮验证恢复

教师首轮验证尝试在第一批因 MMCV 无 CUDA NMS 退出，见 failed-nms.json。从第 20 轮末恢复，光学导出 SHA256 前后相同。RGBS50 队列统一使用 GPU 前向与 MMCV CPU NMS，保留原阈值与类别处理。[看板]（历史看板）

# RGBS50 本机训练 · 2026-12-14

[正式方案 v2](../../experiment/plans/rgbs50-c2kd/README.md) · [数据冻结](../../DataSet/sources/rgbs50/freeze.json) · [序列分配](../../DataSet/sources/rgbs50/groups.json) · [入口](../../tools/baselines/rgbs50/run.py)

queue.json 记录当前任务、后续顺序和完成任务的 Val mAP（0 至 1）。结合系统服务状态与当前任务目录 progress.json 中的 observed_at、updates 判断是否在跑。每轮写 history.json 和 last.pt，末轮导出、重载、验证后写 summary.json。teacher 是光学教师，配置中 A0 表示单端训练，输入来自 train-camera.jsonl，和声呐 A0 分开。验证期间不增加更新数。synthetic.json 和 smoke.json 仅用于联调。

WSL Ubuntu-22.04 用户服务 rgbs50-c2kd.service。若异常先读 queue.json、guard.log、当前日志及 journalctl --user -u rgbs50-c2kd。以下命令仅在守护不可用且确认服务停止、原因已排除后从工作区 PowerShell 执行。跳过已核验的完成项，未完成项从上个完整轮恢复。不要重建数据或更改运行中代码。

```powershell
Set-Location tools/baselines; wsl.exe -d Ubuntu-22.04 -- systemd-run --user --unit=rgbs50-c2kd --collect --same-dir --property=MemoryHigh=5G --setenv=MALLOC_ARENA_MAX=2 --setenv=RGBS50_WORKER_CAP=2 --setenv=OMP_NUM_THREADS=2 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=2 /home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B -u -m rgbs50.run --train
```

正式队列只读 train、val 两组清单。全队列结束后汇总同种子差值，按 M4 相对 A0 平均至少 +1 pp 且至少两个种子为正决定是否值得独立确认。分序列与可见性统计需由已保存的 Val 预测另行计算。
