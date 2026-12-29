# 第 5 步（Step B）完整预登记方案：`RGBS50` 7 类长时序视频流跨数据集验证（`Wave 3 DA-BLOG` + `Wave 6B Online TTA-KD`）

> **实验代号**：`RGBS50-Wave3-And-Wave6B-LongStream-TTA`  
> **所属路线**：[2026-12-18 连续落地路线图](README.md) → 跨数据集第二支柱（将单数据集 UXO 3 类升级为 **UXO 3 类 + RGBS50 7 类长视频流** 双数据集闭环）  
> **状态**：预登记完成，未启动运行  
> **协议与工程红线**：
> 1. 原研究目录只读；全程仅使用 `RGBS50` v2 冻结划分 `train.jsonl / train-camera.jsonl`（19,021 / 12,330 帧）与 `val.jsonl / val-camera.jsonl`（6,518 / 4,082 帧），**`test.jsonl`（`Test6382`）全程封存不读（`test_content_read == False`）**；
> 2. **严守 `handoff.md`（2026-12-17）传输禁令**：**严禁自动向远端 5090 传输或续传 RGBS50 原始帧目录**！本机 WSL（D 盘 pby 联接下的 `DataSet/sources/rgbs50`，87,450 个文件完整）已具备 RTX 5060 Ti GPU 与全部 3 种子声呐底座 `A0-s11/s23/s37` 及光学教师 `teacher-M`，全程在**本机 WSL GPU** 带每轮断点保存执行；
> 3. **在线 TTA 零调参跨数据集迁移**：阶段 B2（`Online TTA-KD`）**一字不改**直接复用 UXO 已冻结的全部超参（`lr=1e-3, anchor_lambda=0.1, gate_thr=0.35, fg_obj_thr=0.25, tau_z=2.0`），检验真正的跨数据集、跨类别数（3 类 → 7 类）零调参泛化能力。

---

## 一、前置代码排雷（执行前必读的关键数据结构事实！）

经本次预登记前只读核查 `DataSet/sources/rgbs50/*.jsonl` 与现有未运行草稿 [run_rgbs50_wave3_lite.py](../../../tools/baselines/run_rgbs50_wave3_lite.py)，发现必须先修正两处 **JSONL 字段映射问题**（否则光学输入全为空或直接报错）：

1. **`train-camera.jsonl`（12,330 行）与 `val-camera.jsonl`（4,082 行）的光学视图存储在 `row["sonar"]` 键下**（这是当初为兼容单流 `LitterPairs(..., sonar_only=True)` 设计的统一单视图键名），其 `row["optical"]` 恒为 `None`！现有 `run_rgbs50_wave3_lite.py` 第 124 行写 `entry = row["optical"]` 会直接报错，必须改为 `entry = row["optical"] if row.get("optical") is not None else row["sonar"]`。
2. **`val.jsonl`（6,518 行）中所有行的 `row["optical"]` 均被置为 `None`**（为防单流声呐评测误读相机）；同样，`train.jsonl`（19,021 行）仅 `10,866` 行内联了 `optical`，而 `train-camera.jsonl` 有 `12,330` 行光学帧。因此：
   - 构建双流配对数据集（`Train19021` 与 `Val6518`）时，**必须按 `sample_id` 关联对应的 `*-camera.jsonl`（取 `cam_row["sonar"]` 作为光学视图）**！
   - 核验后的真实 `Val6518` 精确构成（10 条长视频序列，合计 **6,518 帧**）：其中与 `val-camera.jsonl` 匹配的**双可见帧共 `3,945` 帧（`cam_valid = True`）**，目标移出相机视野的**纯声呐帧共 `2,573` 帧（`cam_valid = False`）**：
     - `ball_and_polyhedron2`: 417 帧（双可见 265） · `connected_polyhedron4`: 880 帧（双可见 233）
     - `connected_polyhedron7`: 610 帧（双可见 563） · `fake_person2`: 1,000 帧（双可见 653）
     - `fake_person7`: 417 帧（双可见 203） · `frustum6`: 1,011 帧（双可见 539）
     - `iron_ball3`: 778 帧（双可见 576） · `octahedron6`: 596 帧（双可见 425）
     - `uuv6`: 160 帧（双可见 104） · `uuv9`: 649 帧（双可见 384）

---

## 二、两阶段连续执行设计（阶段 B1 → 阶段 B2）

### 阶段 B1：完成 Wave 3 `RGBS50 + DA-BLOG`（3 种子 `s11 / s23 / s37`）

1. **退化增强光学支路 `Bcam-deg-rgbs50`（YOLOX-M，7 类）**：
   - 为大幅节省本机 RTX 5060 Ti 训练时间并对齐已有强光学基线，**直接以本机已完训的清水 YOLOX-M 光学权重 `runs/rgbs50-c2kd/teacher-M/optical.pt` 作为初始化**，在 `train-camera.jsonl`（12,330 帧，`d0–d4 + cast` 四效应物理退化增强）上微调 **10 轮**（batch 8，余弦学习率 $2\times 10^{-4} \to 10^{-5}$，每轮保存断点 `last.pt`，完训导出 `bcam-deg-rgbs50/raw_epoch_10.pt` 并评测 `val-camera.jsonl` 清水 `d0` 与中浑 `d2` AP50）。
2. **5 项数学断言自检（`--stage selftest`）**：
   - 校验 `freeze.json` 及 4 个 train/val 清单 SHA-256；
   - 校验冻结 `A0-s11` 与 `Bcam-deg-rgbs50` 参数零梯度、`ΔBox == 0.0`、`ΔObj == 0.0`、`dinf` 及 `cam_valid=False`（纯声呐帧）精确数值恒等回退（`max_diff == 0.0`），留证 `runs/uxo-sonar-regime-fusion-lite/rgbs50-lite/selftest.json`。
3. **训练 3 种子极轻量 `DA-BLOG`（`A0-s11 / A0-s23 / A0-s37`，约 5.3 万可训练参数）**：
   - **提速关键实现**：由于声呐底座 `A0-s{11,23,37}` 与光学底座 `Bcam-deg-rgbs50` 全程 `eval()` 冻结且无几何增强（不翻转以保持与原实现一致），可先对 `Train19021` 一次性或按流缓存声呐原始 head logits（或者直接 batch=16 前向 `torch.no_grad()`），训练 12 轮（`lr=3e-4`, `son_cls_drop=0.25`, `β∈(1.0, 12.0), β_init=8.0`），每轮存断点；
   - 完训后在 `Val6518`（同时报告 `full 6518`、`dual 3945`、`sonar_only 2573`）上完成 10 档（`d0..d4, dinf, cast` + 3 档 OOD）评测，确认：
     - 双可见 `3,945` 帧 `d0` `AP50` 相对 `A0` 提升 **$\ge +4.0$ pp**（3/3 种子为正）；
     - 仅声呐可见 `2,573` 帧全部 10 档精确等于 `A0`（`max_gate == 0.0, ΔAP50 == 0.00 pp`）；
     - 三档 OOD 门值 `< 0.02` 且零掉点。

---

### 阶段 B2：零重训执行 Wave 6B `RGBS50` 长视频流在线自蒸馏（`DQE-Online-TTA-KD`）

`RGBS50` 的 `Val6518` 是 10 条连续拍摄的真实水下目标追踪长视频（每条 160–1,011 帧），且前段天然夹杂“目标在相机视野内（`cam_valid=True`）”与“目标游出相机视野仅声呐可见（`cam_valid=False`）”的真实混合帧，是检验 `DQE-Online-TTA-KD` 最理想的真实场景！

1. **序列内时间切分（与 UXO 100% 同规则）**：
   - 将 `Val6518` 的 10 条序列各自按 `sample_id` 末尾帧号（如 `frustum6/1 → frustum6/1346`）严格升序排列，切分为：
     - **前 40% 适应段**（10 条序列合计约 **2,603 帧**，零 GT 输入；其中自然 `cam_valid=False` 的帧自动触发 `v_cam=0 → g_eff=0` 零更新跳过！）；
     - **后 60% 全黑评测段**（10 条序列合计约 **3,915 帧**，相机强制设为全黑 `dinf`, `v_cam=0`，关闭参数更新，以纯声呐模式推理并按 pooled COCOeval 记分，同时报告后 60% 全量帧及后 60% 原双可见子集与逐类 `AP50`，重点观察 `frustum`、`fake_person`、`uuv`、`octahedron`）。
2. **零调参超参直接迁移**：
   - 仅放开 `A0` 声呐解耦头最后一层分类卷积（7 类 `cls_pred` / `conv_cls`，严格保持 $\Delta\text{Box}\equiv 0,\;\Delta\text{Obj}\equiv 0$）；
   - **一字不改沿用 UXO 冻结超参**：`lr = 1e-3`（Adam）、`anchor_lambda = 0.1`、`gate_thr = 0.35`、`fg_obj_thr = 0.25`、`tau_z = 2.0`。
3. **3 种子（`s11, s23, s37`）× 5 组对照矩阵**：
   - `Frozen-A0`（纯声呐下界）
   - `Tent-ClsHead`（7 类同参单模态熵最小化 TTA 基线）
   - `Ungated-TTA`（仅对 `cam_valid=True` 帧强制 $g_{\text{eff}}\equiv 1$ 无退化门控）
   - **`DQE-Online-TTA-KD`（本文方法）**
   - `Oracle-Clear-DABLOG`（后 60% 评测段保留真实清水相机与自然 `cam_valid` 跑静态 `DA-BLOG` 上界）
   - 覆盖 **Episodic**（场景 A `d0 → dinf` + 场景 B `ood_marine_snow → dinf` & `ood_d5_veil → dinf`）与 **Continual**（10 条长序列连续不重置流：正序 + 3 随机序 `101/202/303`）。

---

## 三、最小代码改动与预计耗时

1. **修正并升级 `tools/baselines/run_rgbs50_wave3_lite.py`**：
   - 修复 `train-camera.jsonl` / `val-camera.jsonl` 的 `row["sonar"]` 字段读取，以及 `train.jsonl / val.jsonl` 按 `sample_id` 关联 `*-camera.jsonl` 光学视图（启动时断言 `Val6518` 双可见帧数精确 `== 3945`、纯声呐帧数精确 `== 2573`！）；
   - 支持 `--cam-init runs/rgbs50-c2kd/teacher-M/optical.pt` 热启动微调 10 轮与每轮断点续训。
2. **新建 `tools/analysis/eval_rgbs50_wave6b_online_tta.py`**：
   - 完整移植 UXO Wave 6 的 4 项运行时硬断言（零 GT 输入、冻结模块 `max_frozen_delta == 0.0`、算子前向等价、更新帧与 `g_eff` 统计）；
   - 输出目录：`runs/uxo-sonar-regime-fusion-lite/rgbs50-wave6b-tta/`。
3. **本机 RTX 5060 Ti 预计总耗时**：
   - 阶段 B1：`Bcam-deg-rgbs50` 热启动 10 轮约 35–45 分钟 + 3 种子 `DA-BLOG`（可预提/缓存声呐与相机特征或 batch=16 无梯度前向）约 60–80 分钟；
   - 阶段 B2：`Val6518` 在线 TTA 3 种子 5 组对照（缓存特征后）仅约 **10–15 分钟**！
   - 若希望挂看板跟踪阶段 B1 本机训练，同步在本地 `monitor.py` / `app.js` 注册 `rgbs50_wave3_*` 状态文件即可。

---

## 四、成功判据与停止条件

- **阶段 B1 过线门槛（进入 B2 前置条件）**：
  1. `selftest.json` 5 项全过，且 `Val6518` 双可见帧数校验精确为 `3,945`；
  2. `Val6518` 双可见子集 `d0` `AP50` 3 种子均值相对 `A0` 净增 **$\ge +4.0$ pp**（3/3 正），纯声呐 `2,573` 帧精确 `0.00 pp` 无损，三档 OOD 零毒害。
- **阶段 B2 成功标准（跨数据集双闭环达成）**：
  1. `DQE-Online-TTA-KD` 在 `Val6518` 后 60% 全黑段（全量 `3,915` 帧及双可见序列子集）相对 `Frozen-A0` 取得 **3/3 种子一致正向增益**，且显著优于单模态 `Tent-ClsHead`；
  2. 在 `ood_marine_snow` 与 `ood_d5_veil` 毒流下保持毒帧零更新（或零掉点），显著优于 `Ungated-TTA`；
  3. 全程 `Test6382` 未被读取（`test_content_read == False`）。

---

## 五、可直接复制的 Agent 执行提示词（Step B）

```text
请严格按预登记方案 `experiment/plans/2026_12_18/step5_stepB_rgbs50_longstream_online_tta.md` 在**本机 WSL GPU** 上连续执行 **Step B（`RGBS50` 7 类长时序视频流跨数据集验证：阶段 B1 `Wave 3 DA-BLOG` + 阶段 B2 `Wave 6B DQE-Online-TTA-KD`）**。

请先阅读：`AGENTS.md`、`handoff.md`、`experiment/plans/2026_12_18/step5_stepB_rgbs50_longstream_online_tta.md`，以及参考代码 `tools/baselines/run_rgbs50_wave3_lite.py`、`tools/baselines/marine_debris_c2kd/data.py`、`tools/analysis/diag_rgbs50_oracle_cls.py` 和 `tools/analysis/eval_uxo_wave6_online_tta.py`。

执行要求与硬红线：
1. 原研究目录只读；全程仅使用 `DataSet/sources/rgbs50/{train,val,train-camera,val-camera}.jsonl`，**严禁读取 `test.jsonl`（`Test6382`）**；**严禁自动向远端 5090 传输或续传 RGBS50 图像文件**（全程在本机 WSL RTX 5060 Ti 上运行，开启 `num_workers=0, pin_memory=False` 与每轮断点保存）。
2. **先修复 `tools/baselines/run_rgbs50_wave3_lite.py` 的 JSONL 字段映射问题**：
   - `train-camera.jsonl` 与 `val-camera.jsonl` 的光学视图存放在 `row["sonar"]` 字段中；
   - 加载 `train.jsonl`（19,021 帧）和 `val.jsonl`（6,518 帧）构建双流配对数据时，必须按 `sample_id` 关联对应的 `*-camera.jsonl` 补齐光学视图，并硬断言 `Val6518` 中 `cam_valid == True` 精确为 `3,945` 帧、`cam_valid == False` 精确为 `2,573` 帧。
3. **执行阶段 B1（Wave 3 `RGBS50 + DA-BLOG`）**：
   - 以已有 `runs/rgbs50-c2kd/teacher-M/optical.pt` 热启动微调 10 轮得到 `Bcam-deg-rgbs50`；
   - 跑 `--stage selftest` 通过 5 项数学断言（含 `cam_valid=False` 与 `dinf` 精确零误差回退）；
   - 在冻结 `A0-s11 / A0-s23 / A0-s37` 上完成 3 种子 `DA-BLOG` 训练（可缓存冻结特征加速）与 `Val6518` 10 档评测，核验双可见 `d0` 提升 >= +4.0 pp（3/3 正）且 OOD 零毒害（若作为训练任务挂后台，同步接入本地/公网看板并通过接口实测）。
4. **无缝执行阶段 B2（Wave 6B `RGBS50` 10 条长视频流 `DQE-Online-TTA-KD`）**：
   - 新建 `tools/analysis/eval_rgbs50_wave6b_online_tta.py`，将 `Val6518` 10 条序列按帧号严格升序切为前 40% 适应段（零 GT，自然 `cam_valid=False` 帧自动 `v_cam=0` 零门控跳过）→ 后 60% 全黑（`dinf`, `v_cam=0`）纯声呐评测段；
   - **一字不改**直接复用 UXO 冻结超参（仅更新 7 类声呐分类头最后一层卷积，`ΔBox=0, ΔObj=0`，`lr=1e-3, anchor_lambda=0.1, gate_thr=0.35, fg_obj_thr=0.25, tau_z=2.0`）及 4 项运行时硬断言；
   - 跑完 3 种子（`s11, s23, s37`）× 5 组对照（`Frozen-A0`、`Tent-ClsHead`、`Ungated-TTA`、`DQE-Online-TTA-KD`、`Oracle-Clear-DABLOG`）× Episodic（`d0 / ood_marine_snow / ood_d5_veil`）与 Continual（10 序列正序 + 3 随机序），输出全体、原双可见序列帧及 7 类逐类 `AP50 / mAP@[.5:.95]`。
5. 结果分别落盘至 `runs/uxo-sonar-regime-fusion-lite/rgbs50-lite/` 与 `runs/uxo-sonar-regime-fusion-lite/rgbs50-wave6b-tta/`，先用白话汇报阶段 B1 与 B2 核心数字，并同步更新 `experiment/results.md`、`handoff.md`、`runs/README.md` 与 `tools/analysis/README.md`。
```
