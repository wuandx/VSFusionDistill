# 预登记执行方案：Wave 2D — `SonarAug` 声学增强下的 8 种子跨模态蒸馏补全与一次性盲测

- **日期**：2026-12-17
- **实验代号**：`Wave 2D`（`wave2d-sonaraug-kd`）
- **执行主机**：远端 RTX 5090 D v2（`/root/wzl/uxo-sonar-regime-fusion-lite`）
- **前置已有产物（保留不重跑）**：
  - `b0-sonaraug` `seed 0–7`（8/8 已完成，本地路径：`runs/uxo-sonar-regime-fusion-lite/wave2/b0-sonaraug/seed0..7/`）
  - `c1-zs-sonaraug` `seed 0–2`（3/8 已完成，本地路径：`runs/uxo-sonar-regime-fusion-lite/wave2/c1-zs-sonaraug/seed0..2/`）
  - 无增强组 `B0 / C1-orig / C1-zs` `seed 0–7` 在 `Val1531` 与 `Test1449`（含 `clean-13`）的完整读数已齐全（`runs/uxo-sonar-regime-fusion-lite/8seed-b8/test1449_summary.json`）。

---

## 1. 预登记要素（遵循 `AGENTS.md` 硬规矩 9）

1. **实验目的**：
   - 将论文**表 2（离线跨模态蒸馏）**补全为“**无声学增强组 vs 加声学增强 `SonarAug` 组** × **验证集 `Val1531` + 测试集 `Test1449`（含 `clean-13`）**”的全满格 8 种子对称对照表。
   - 检验在引入通用物理声学外观增强（`SonarAug`）后：（a）传统固定温度蒸馏（`C1-orig-SonarAug`）是否依然存在负迁移；（b）Z-Score 去饱和蒸馏（`C1-zs-SonarAug`）在完整 8 种子下相对 `B0-SonarAug` 的净效应与 95% 置信区间。
2. **唯一改动**：
   - 在与 `b0-sonaraug` 完全相同的 `Train1445`、`SonarAug`（`p=0.5`）、`yolox_s_coco.pth` 初值、9,050 步、`UXO_DETERMINISTIC=1` 配方下，仅切换离线蒸馏损失：`c1-orig-sonaraug`（`kd_form="orig"`，$\tau=2, w=2.0$）与 `c1-zs-sonaraug`（`kd_form="zs"`，Z-Score + $\tau_z=2, w=1.0$），共用同一冻结清水教师 `tcam.pth` 与缓存 `tcam-ranked-train1445.pt`。
3. **主对照**：
   - 组内同种子配对对照：`c1-orig-sonaraug − b0-sonaraug`、`c1-zs-sonaraug − b0-sonaraug`、`c1-zs-sonaraug − c1-orig-sonaraug`（`df=7` 配对 $t$ 检验）。
4. **判定标准与记分规则**：
   - 训练与中间核验严格只看 `Val1531`，绝不读取 `Test1449` 调参。
   - 全部 13 组训练完成、权重回收并核验 `updates == 9050`、`deterministic == true`、`test_content_read == False` 后，对全部完成模型在 `Test1449`（20 条录音）与 `clean-13`（13 条录音 / 885 对）上执行**唯一一次只读盲测记分**并登记（遵循 2026-12-07 测试集记分规则）。
5. **停止条件**：
   - 任一训练臂出现 `NaN/Inf`、非零退出、`updates != 9050` 或教师权重哈希漂移，立即中止该组排查，不删改历史种子。
6. **可选扩展（按用户需要）**：
   - 主任务是补齐 13 组单流底座（填满表 2）。如后续需要把 `c1-zs-sonaraug`（8 种子）也接入 `DA-BLOG` 填进表 3A/表 3B 第二组，可在主任务完成后单独跑 8 组 `DA-BLOG`（每组 3,620 步，8 组合计约 1 小时）。

---

## 2. 本次需补训清单（共 13 组）

| 臂名 | 需补种子 | 组数 | 单组步数 | 5090 预计耗时 |
| :--- | :--- | :---: | :---: | :--- |
| `c1-zs-sonaraug` | `seed 3, 4, 5, 6, 7`（保留已有 `seed 0–2`） | 5 | 9,050 | ~1.5 小时（2–3 路并行约 40–50 分钟） |
| `c1-orig-sonaraug` | `seed 0, 1, 2, 3, 4, 5, 6, 7` | 8 | 9,050 | ~2.5 小时（2–3 路并行约 1–1.2 小时） |
| **合计** | — | **13** | 9,050/组 | 串行 ~4 小时 / 2 路并行 ~2 小时 |

> **显存提示**：5090 D v2 显存 24 GB，单路 YOLOX-S（batch 8）约占 4.5–5.5 GB，可稳定 **2 路并行**（如 Worker A 跑 `c1-zs-sonaraug:3,4,5,6,7`，Worker B 跑 `c1-orig-sonaraug:0,1,2,3,4,5,6,7`），`num_workers=0, pin_memory=False` 保持不变以防 pin-memory OOM。

---

## 3. 代码改动清单（最小改动）

1. **修改 `tools/baselines/run_uxo_wave2_sonaraug.py`**（仅新增 1 个 `elif` 分支，不动已有 `b0-sonaraug` 与 `c1-zs-sonaraug` 逻辑）：
   ```python
   elif arm == "c1-orig-sonaraug":
       rkd.train_arm_kd(
           kd_form="orig",
           out_dir=out_dir,
           seed=seed,
           total_steps=9050,
           batch_size=8,
           use_flip=True,
           eval_every_epochs=10,
       )
   ```
   同步至远端 5090：`/root/wzl/uxo-sonar-regime-fusion-lite/tools/baselines/run_uxo_wave2_sonaraug.py`。
2. **新增远端启动脚本**（例如 `/root/wzl/uxo-sonar-regime-fusion-lite/run_wave2d_sonaraug_kd_5090.sh`）：
   - 开启 `export UXO_DETERMINISTIC=1` 与 `export CUBLAS_WORKSPACE_CONFIG=:4096:8`；
   - 2 路并发执行：
     - 路 1：`python tools/baselines/run_uxo_wave2_sonaraug.py --jobs c1-zs-sonaraug:3,c1-zs-sonaraug:4,c1-zs-sonaraug:5,c1-zs-sonaraug:6,c1-zs-sonaraug:7 > runs/uxo-sonar-regime-fusion-lite/wave2/wave2d-zs.log 2>&1 &`
     - 路 2：`python tools/baselines/run_uxo_wave2_sonaraug.py --jobs c1-orig-sonaraug:0,c1-orig-sonaraug:1,c1-orig-sonaraug:2,c1-orig-sonaraug:3,c1-orig-sonaraug:4,c1-orig-sonaraug:5,c1-orig-sonaraug:6,c1-orig-sonaraug:7 > runs/uxo-sonar-regime-fusion-lite/wave2/wave2d-orig.log 2>&1 &`
   - **脚本末尾必须带 `wait`**！
3. **新增一次性盲测记分脚本**（完训回收后才执行）：
   - 参考 `tools/baselines/score_uxo_wave2c_sonaraug_test1449.py`，编写 `tools/baselines/score_uxo_wave2d_sonaraug_kd_test1449.py`，对 `c1-zs-sonaraug`（`seed 0–7`）和 `c1-orig-sonaraug`（`seed 0–7`）在 `Test1449`（20 条录音）与 `clean-13`（885 对）上执行一次性纯声呐推理记分，输出至：
     - `runs/uxo-sonar-regime-fusion-lite/wave2/wave2d_val1531_8seed_summary.json`
     - `runs/uxo-sonar-regime-fusion-lite/wave2/wave2d_test1449_8seed_summary.json`

---

## 4. 远端 5090 启动与看板 4 项硬验收（强制要求，不可跳过）

遵循 `AGENTS.md` 中的**训练启动必接看板与上线验收规范（2026-12-16）**：

1. **防中断托管**：
   - 通过 Windows 持久计划任务（`Register-ScheduledTask` + 脚本末尾 `wait`，任务名如 `UXOWave2DSonarAugKD5090`）在 5090 启动，禁止仅用交互式 SSH `nohup`/`setsid`。
2. **前后端全链路注册**：
   - 更新 `dashboard/fusion_camera_probe.py` 并同步至 5090 `/root/wzl/uxo-sonar-regime-fusion-lite/camera_probe.py`（按 `/proc/*/cmdline` 的 `\0` 拆分匹配 `wave2d` / `run_uxo_wave2_sonaraug.py`）；
   - 在 `dashboard/monitor.py` 注册任务 ID（必须匹配 `dashboard/static/app.js` 的 `canLink(id)` 白名单，例如 `wave2d_c1_zs_sonaraug` 与 `wave2d_c1_orig_sonaraug`，总步数 `9050`），并在 `regime_patterns` 加入完成后发现路径；
   - 如改动 `dashboard/static/app.js`，必须跑 `node --check dashboard/static/app.js`。
3. **重启并实测 3 个公网接口**：
   - `http://dashboard.example.invalid:8420/api/overview` 可见任务且 `state == "training"`、`connected == true`；
   - `http://dashboard.example.invalid:8420/api/run?id=wave2d_c1_zs_sonaraug` 与 `wave2d_c1_orig_sonaraug` 均返回 `HTTP 200`，有实时 `progress`、`gpu`、`logs`；
   - `http://dashboard.example.invalid:8420/app.js` 已生效且 `canLink("<TASK_ID>") === true`。
4. **全部通过后**才能向用户汇报启动完成。

---

## 5. 完训回收、记分与文档回填清单

1. **回收至本地**：
   - `runs/uxo-sonar-regime-fusion-lite/wave2/c1-zs-sonaraug/seed3..7/`
   - `runs/uxo-sonar-regime-fusion-lite/wave2/c1-orig-sonaraug/seed0..7/`
2. **完整性核验**：
   - 全部 13 组 `status.json` 核验：`updates == 9050`、`deterministic == true`、`test_content_read == False`、`init_sha256` 一致、`tcam` 哈希一致、`raw_sha256` 落盘核对。
3. **汇总与一次性盲测**：
   - 汇总 `Val1531` 8 种子均值、标准差与配对 $t$ 区间（`df=7`）；
   - 执行 `Test1449` 与 `clean-13` 唯一一次盲测记分并保存 JSON。
4. **回填目标文件**：
   - `paper/da_cmold_sonar_regime_manuscript.md`：**表 2** 升级为“无声学增强组（`Val1531` + `Test1449`） + 加声学增强 `SonarAug` 组（`Val1531` + `Test1449`）”全满格 8 种子对称表，同步更新第 IV-B、IV-F 节正文与摘要/结论；
   - `paper/da_cmold_sonar_regime_talk.md`：同步更新实验一（表 2）与实验五（表 6）读数；
   - `experiment/results.md` 与 `handoff.md`：登记 Wave 2D 完整读数与产物路径。
