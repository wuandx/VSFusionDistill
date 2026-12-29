# UXO C²KD · 本机正式训练

[预登记](../../experiment/plans/c2kd-marine-debris.md) · [公网看板]（历史看板） · [三种子对比]（历史看板）

2026-12-14 北京时间 14:25，Ubuntu-22.04 中的 RTX 5060 Ti 16 GB 启动单卡队列。原 `uxo-sonar-regime-aux-kd` 队列已发 TERM 停止，进程组已退出，当时训练项为 A4 seed 9。既有运行目录保留。

14:57，A0 seed 11 在第 34 轮首批写进度时遇到 WSL `replace` 的 `PermissionError: [Errno 13]`。在临时文件上用 Windows 读句柄复现同样的拒绝，句柄释放后替换成功，实际持锁进程未确认。原异常保存在 [日志](../../ARTIFACTS.md#workflow-local-artifacts)，队列失败快照见 [JSON](a0-s11/2026-12-14-145730-failed-queue.json)。修复为原子落盘遇短时文件占用时重试，进度文件持续拒绝访问时留日志并继续训练。15:00 自动核验原配置和断点，从第 33 轮末的 5,973 步恢复。光学教师已完成并复用原权重。

- 数据接入见 [freeze.json](../../ARTIFACTS.md#workflow-local-artifacts)。Train1445 / Val1531 来自 `recording-pairs-sonar-regime-20261212`。双端各一框，使用已有发布帧映射加唯一标注目标作为实例对应代理。录音和同模态文件字节指纹互斥，有三个采集来源组重叠。本轮封存 Test。光学教师使用 Train 内 1,190 对的相机侧训练，并在另外三条 Train 录音的 255 张相机图上诊断。
- GPU [预检](preflight.json) 使用真实数据的独立试跑批次。M3 双端 8 对、通过 3 对，反传、更新和低阈 GPU NMS 已完成，PyTorch 峰值保留显存 4,462 MiB。试跑权重没有写入正式队列。
- 正式顺序为 teacher → seed 11 的 A0 / M1 / M3 → seed 23 三臂 → seed 37 三臂。各声呐臂 50 轮、9,050 步，第 50 轮声呐末轮 raw 固定评测。光学教师同为 50 轮、7,450 步。所有 M1 / M3 从同一光学权重起步。两端 YOLOX-S，640 BGR、batch 8、BF16 前向与 FP32 损失和评测。
- `queue.json` 记录队列状态，单组 `progress.json` 按批刷新，`history.json` 保存逐轮统计。M1/M3 的逐录音、逐类有效配对和门控通过数写入 `coverage`。每轮原子保存 `last.pt`，包含模型、优化器和随机状态。完成后导出 `sonar.pt` 或 `optical.pt`，重新加载后生成 COCO 预测和指标。声呐组完成即更新 `comparison.json`，三对齐全时给出平均差和确认门槛结果。

查看队列服务和权重目录：

```powershell
wsl -d Ubuntu-22.04 -e systemctl --user status uxo-c2kd-training.service --no-pager
Get-Content -Raw -Encoding UTF8 runs/uxo-c2kd-sonar-regime/queue.json
```

队列服务停止后，从工作流的 `tools/baselines` 目录重新提交同一服务即可续训。已完成的组自动跳过，进行中的组恢复到最近保存的完整轮。若 systemd 保留失败记录，先执行 `systemctl --user reset-failed uxo-c2kd-training.service`。

```powershell
Push-Location tools/baselines
try {
    wsl -d Ubuntu-22.04 -e systemd-run --user --unit=uxo-c2kd-training --same-dir --setenv=CUBLAS_WORKSPACE_CONFIG=:4096:8 --setenv=OMP_NUM_THREADS=2 /home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python -B -u -m marine_debris_c2kd.uxo queue
} finally {
    Pop-Location
}
```
