# 单项损失的 16 组确定性训练

2026-12-02 北京时间约 02:14，5090 的四个首批学生开始实际更新。全部 16 组固定同一张 RTX 5090 D v2，Train2091、Val725、相机教师、硬件及评测规则见预登记。每个 seed 包含四套硬损失的 A/C。前四组实际初始模型 SHA-256 均为 `34266e53ba1d59c304f99c77fbe784811bb97039000e77a2c354d429a8d8016e`。显存总量 24,455 MiB，预检可用 23,604 MiB。调度按实时可用显存错峰启动，最多四个并发，保留 2 GiB。已有 200 轮同机四臂并跑需约 4.5–5.35 小时/臂。本轮严格确定性总时长初估 21–32 小时，实际以进度和完成证据为准。[预登记](protocol.md) · [预检与输入指纹](preflight.json) · [最近状态](progress.json)

远端工作目录为 `/root/wzl/cmold-single-loss-2091`。Windows 任务 `CMOLDSingleLoss2091Deterministic` 托管 WSL 队列。每个臂独立锁定，成功后写入本臂 `accepted.json`。中断重启时跳过仍有锁的在训进程及通过核验的终点，未完成臂在新的尝试目录按严格相同的种子和初始化从头训练，保留原目录并逐项对回原尝试已完成的 epoch，最多自动尝试两次。[训练入口](worker.py) · [队列](schedule_arms.py)

在工作流根运行以下命令。第一条刷新状态和近期日志；第二条将已通过验收各臂的预测、配置和逐批记录收回到 `evidence/`，按原始 Val725 COCO 再算各节点并保存 `results.json`。非管理员中断的调度可用第三条继续。任务执行期间重复提交会由同名任务和远端锁保护。

```powershell
python -B experiment/archive/cmold-single-loss/factorial/manage.py status
uv run --isolated --with pycocotools==2.0.11 python -B experiment/archive/cmold-single-loss/factorial/collect.py
python -B experiment/archive/cmold-single-loss/factorial/manage.py start
```

最初的预检因本目录的调度器曾命名为 `queue.py` 而遮蔽 Python 标准库。修正为 `schedule_arms.py` 后，远端输入、教师、配置与源代码哈希全部通过。失败日志和当时的调度文件留在该实验远端 `attempts/preflight-module-name/`；首次预检失败时尚无训练进程。

首波四臂均已通过完整第一轮的成员顺序与镜像核验，2,091 次访问指纹逐位一致。原生 C 与只改 (21) 的 C 首次配对分别在第 10 / 66 步，首轮分别有 1,997 / 1,551 次图像访问形成至少一个配对。两臂的相机教师权重相同。这些是早期训练读数，末轮比较按预登记另算。[首波直接核验](first-wave-verification.json) · [监视与终点收集](watch.py)
