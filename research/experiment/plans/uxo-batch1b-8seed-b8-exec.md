# 当前执行分方案（1B）：8 种子 β=8 校准主闭环 + 5090 四路并行部署与看板接入

> **给执行模型的定位**：本分方案对应总方案 [uxo-sci-4batch-master-plan.md](uxo-sci-4batch-master-plan.md) 中的 **1.7 与 1.8**。所有前置权重与代码改动已就绪，请严格按以下步骤顺序执行、逐步核验，**不要重复上传已有数据、不要覆盖历史 `pilot/`、不要读取 `Test885` 或 `Test1449`**。

---

## 0. 已就绪资产清单（先核对，勿重复做）

1. **5090 环境与 SSH 连接方式（极重要！）**：
   - **不要用 Windows `ssh.exe`**（在 WSL 内易挂死），统一使用 Linux `ssh` + `~/.ssh/id_5090_workstation`：
     ```bash
     SSH5090="ssh -i ~/.ssh/id_5090_workstation -o BatchMode=yes -o IdentitiesOnly=yes -o ServerAliveInterval=30 Administrator@workstation.example.invalid"
     ```
   - **Windows cmd 转义注意**：远端默认 shell 是 Windows cmd，命令行中不要出现未转义的 `>`、`;`、`||`、`2>/dev/null`；写远端文件一律用 `cat local_file | $SSH5090 "wsl -u root -- tee /remote/path" > /dev/null`。
   - 远端工作目录：`/root/wzl/uxo-sonar-regime-fusion-lite/`
   - 远端 Python 环境：`/usr/bin/python3` + `PATH=/usr/lib/wsl/lib:...` + `PYTHONPATH=/root/wzl/compact_camera_m_teacher/source:/root/wzl/envs/site-packages`。
2. **24 份声呐输入权重已全部上传至 5090**：
   - `/root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/inputs/{b0-sonar,c1-orig,c1-zs}-seed{0..7}.pth`（共 24 个文件）。
   - 冻结相机权重：`/root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/bcam-deg-regime/raw_epoch_9050steps.pth`。
3. **本地已写好的脚本与看板改动**：
   - 训练入口：[tools/baselines/queue_uxo_regime_fusion_8seed.py](../../tools/baselines/queue_uxo_regime_fusion_8seed.py)（已上传至 5090，固定 `BETA = (1.0, 12.0, 8.0)`、`drop=0.25`、输出至 `runs/uxo-sonar-regime-fusion-lite/8seed-b8/`）。
   - 4 路并行启动脚本：[tools/baselines/run_uxo_regime_fusion_8seed_5090.sh](../../tools/baselines/run_uxo_regime_fusion_8seed_5090.sh)（**待上传至 5090**）。
   - 看板探针：[dashboard/fusion_camera_probe.py](../../dashboard/fusion_camera_probe.py)（已增加 `fusion_8seed` 4 路采集，**待上传覆盖 5090 `/root/wzl/uxo-sonar-regime-fusion-lite/camera_probe.py`**）。
   - 看板后端：[dashboard/monitor.py](../../dashboard/monitor.py)（已增加 `FUSION_8SEED` 24 条记录 `regime_fusion_b8_{b0,orig,zs}_s{0..7}`，**待重启本机 8770 看板服务使其生效**）。

---

## Step 1：核对 5090 GPU 空闲与 24 份输入权重完整性

```bash
SSH5090="ssh -i ~/.ssh/id_5090_workstation -o BatchMode=yes -o IdentitiesOnly=yes -o ServerAliveInterval=30 Administrator@workstation.example.invalid"
$SSH5090 "wsl -u root -- nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader"
$SSH5090 "wsl -u root -- ls -1 /root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/inputs"
```
**通过标准**：5090 空闲（显存 < 1 GiB）；`inputs/` 下正好列出 `b0-sonar / c1-orig / c1-zs` × `seed0..seed7` 共 24 个 `.pth` 文件。

---

## Step 2：同步并行启动脚本与远端看板探针到 5090

```bash
SSH5090="ssh -i ~/.ssh/id_5090_workstation -o BatchMode=yes -o IdentitiesOnly=yes -o ServerAliveInterval=30 Administrator@workstation.example.invalid"

# 1. 上传 4 路并行启动脚本并赋可执行权限
cat tools/baselines/run_uxo_regime_fusion_8seed_5090.sh | $SSH5090 "wsl -u root -- tee /root/wzl/uxo-sonar-regime-fusion-lite/tools/baselines/run_uxo_regime_fusion_8seed_5090.sh" > /dev/null
$SSH5090 "wsl -u root -- chmod +x /root/wzl/uxo-sonar-regime-fusion-lite/tools/baselines/run_uxo_regime_fusion_8seed_5090.sh"

# 2. 上传更新后的远端看板探针（覆盖 camera_probe.py）
cat dashboard/fusion_camera_probe.py | $SSH5090 "wsl -u root -- tee /root/wzl/uxo-sonar-regime-fusion-lite/camera_probe.py" > /dev/null

# 3. 冒烟验证远端探针输出合法 JSON 且包含 fusion_8seed 字段
$SSH5090 "wsl -u root -- python3 /root/wzl/uxo-sonar-regime-fusion-lite/camera_probe.py /root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/bcam-deg-regime" | python3 -c "import sys,json; d=json.load(sys.stdin); print('probe ok, has fusion_8seed:', 'fusion_8seed' in d, 'lanes:', sorted(d.get('fusion_8seed',{}).get('lanes',{}).keys()))"
```
**通过标准**：打印 `probe ok, has fusion_8seed: True lanes: ['0', '1', '2', '3', '4', '5', '6', '7']`。

---

## Step 3：重启本机 8770 看板服务，让 24 条 `regime_fusion_b8_*` 上线

1. 先检查本机（Windows 侧或 WSL 侧）当前监听 8770 端口的进程归属（注意不要误杀 `rgbs50-c2kd` 训练进程！）：
   ```bash
   ps -ef | grep -E "dashboard|8770" | grep -v grep
   ```
   若在 Windows 侧运行，可用 `powershell.exe -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'dashboard|8770' } | Select-Object ProcessId,CommandLine"` 查出真实 PID 并安全重启（沿用原启动参数；参见 `dashboard/README.md`）。
2. 重启后核验公网 API 是否已露出 `regime_fusion_b8_b0_s0` 等 24 条记录：
   ```bash
   curl -s http://dashboard.example.invalid:8420/api/overview | python3 -c "import sys,json; d=json.load(sys.stdin); ids=[x['id'] for x in d.get('current',[]) if x['id'].startswith('regime_fusion_b8_')]; print('b8 dashboard items:', len(ids), ids[:4])"
   ```
**通过标准**：`b8 dashboard items: 24`。

---

## Step 4：在 5090 上先过 5 项 CUDA 自检，再启动 4 路并行训练

```bash
SSH5090="ssh -i ~/.ssh/id_5090_workstation -o BatchMode=yes -o IdentitiesOnly=yes -o ServerAliveInterval=30 Administrator@workstation.example.invalid"

# 启动（脚本内部先同步跑完 --selftest-only，通过后再 nohup 拉起 4 路并行：lane0=0,1 / lane1=2,3 / lane2=4,5 / lane3=6,7）
$SSH5090 "wsl -u root -- bash /root/wzl/uxo-sonar-regime-fusion-lite/tools/baselines/run_uxo_regime_fusion_8seed_5090.sh"
```

### 启动后 60 秒内必须完成的 4 项实证核验（严禁盲报“已启动”）
```bash
# 1. 核验 selftest 5/5 PASS
$SSH5090 "wsl -u root -- cat /root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/8seed-b8/selftest.json"

# 2. 核验 4 个真实训练进程 PID 都在跑
$SSH5090 "wsl -u root -- pgrep -af queue_uxo_regime_fusion_8seed.py"

# 3. 核验 5090 GPU 显存与利用率
$SSH5090 "wsl -u root -- nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader"

# 4. 核验 4 路日志均已进入训练（出现 PHASE training 与 FIRST UPDATE / ep 1/20）
$SSH5090 "wsl -u root -- tail -n 5 /root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/fusion-8seed-b8-lane0.log /root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/fusion-8seed-b8-lane1.log /root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/fusion-8seed-b8-lane2.log /root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/fusion-8seed-b8-lane3.log"
```

### 显存 / OOM 应急降级方案
- 5090 显存为 24,455 MiB，4 路并行预计占用 ~14–18 GiB（每路 ~3.5–4.5 GiB）。
- **如果任意一路报 `CUDA out of memory`**：
  1. 保留原始失败日志（重命名为 `fusion-8seed-b8-lane*-attempt1-oom.log`）；
  2. 立即降级为 **2 路并行**（`lane0: --seeds 0,1,2,3`，`lane1: --seeds 4,5,6,7`），`queue_uxo_regime_fusion_8seed.py` 已内置断点跳过逻辑（已有 `status.json` 的组自动跳过），直接续跑即可。

---

## Step 5：24 组完训后的回收、补齐 8 种子诊断与验收

预计 4 路并行总耗时 **~45–65 分钟**（每组 20 轮 + 10 档 Val1531 评测约 8–10 分钟，每路 6 组）。

1. **检查 24 份 `status.json` 全部落盘**：
   ```bash
   $SSH5090 "wsl -u root -- ls /root/wzl/uxo-sonar-regime-fusion-lite/runs/uxo-sonar-regime-fusion-lite/8seed-b8/*/status.json" | wc -l
   ```
   必须为 `24`。
2. **拉回 24 份 `status.json` 与 `selftest.json` 到本地 `runs/uxo-sonar-regime-fusion-lite/8seed-b8/`**（权重 `.pth` 与预测 `.json` 留在 5090 备后续复算，不占本地空间）。
3. **补齐 seed 3–7 的 Oracle-Cls 与 4 类手工规则基线**（复用已缓存的 `val1531_iqm_10levels.json`，在 5090 上把 `SEEDS = (0,1,2)` 扩为 `range(8)` 跑一次，仅需 ~5 分钟），凑齐完整 8 种子 `Oracle-Cls` 与 `Rule-*` 对照。
4. **逐项核对 5 条过关验收闸门**：
   - [ ] `selftest.json` 5/5 PASS（`dinf` / `camera_valid=False` / 噪点误差 0.0，bbox/obj 变动 0.0，冻结权重变动 0.0）；
   - [ ] 24/24 组 7 标准档门控严格单调（`d0 > d1 > d2 > d3 > d4 > dinf=0`）且 `|cast − d0| < 0.05`；
   - [ ] 24/24 组 3 档 OOD 门值 `< 0.02` 且相对 `dinf` 零掉点；
   - [ ] `B0 + Lite` 与 `C1-zs + Lite` 的 8 种子均值在 `d0–d2` 的 AP50 增益均达到各自 Oracle-Cls 增益的 **50% 以上**；
   - [ ] 计算 8 种子配对 t 检验（`C1-zs + Lite` vs `B0 + Lite`、`C1-zs + Lite` vs `C1-zs`、`B0 + Lite` vs `B0`，覆盖 `d0`、`avg(d0:d2)`、`avg(d0:dinf)`、`OOD`）。

---

## Step 6：收尾登记（完成后必须执行）

1. 在总方案 [uxo-sci-4batch-master-plan.md](uxo-sci-4batch-master-plan.md) 中把 **1.7** 和 **1.8** 勾选 `[x]` 并加 `~~删除线~~`，附上结果路径与日期。
2. 在 [experiment/results.md](../results-2026-12-29.md) 顶部新增条目，如实登记 8 种子均值 ± SD、95% 配对 t 区间、门控单调与 OOD 止损读数、学得的 `β` 区间，以及 `Test885 / Test1449` 未访问证明。
3. 更新 [handoff.md](../../handoff-2026-12-29.md) 顶部，说明第一批主闭环已完结、准备进入第二批（消融 A/B/C/D）。
