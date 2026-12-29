# 第 1 步（Wave 5）完整预登记方案：同坐标系 `DA-BLOG → SonarAug` 空间一致性蒸馏

> **实验代号**：`UXO-Wave5-Spatial-DABLOG-KD`  
> **所属路线**：[2026-12-18 连续落地路线图](README.md) → 第 1 步（离线 KD 探路）  
> **状态**：预登记完成，未启动训练  
> **协议红线**：严格遵守 `AGENTS.md` 硬规矩。原研究目录只读；全程仅使用 `Train1445 / Val1531`，**严禁读取或评测 `Test1449`**；强制 `UXO_DETERMINISTIC=1` 与 `num_workers=0, pin_memory=False`；上 5090 启动必须通过 Windows 持久计划任务并完成看板 4 项硬验收。

---

## 一、研究目的与核心科学问题

在 `Wave 2D`（8 种子确定性实证）中，基于清水相机教师 `Tcam` 的跨坐标系 Top-K 排序蒸馏（`C1-orig-SonarAug` / `C1-zs-SonarAug`）在未见留出集 `Test1449` 上相对 `B0-SonarAug` 的 95% 置信区间均跨零；同期 `PGFDet`（2026-12-16）中的 `CMHD` 离线蒸馏对照同样大幅落后单模态与融合基线。其共同瓶颈在于：**光学教师位于透视坐标系 $(u_c, v_c)$，与声呐极坐标 FPN 网格 $(r, \theta)$ 缺乏逐格点空间对应**，跨坐标系蒸馏只能做粗糙的排序配对，丢失了空间位置与多尺度响应结构。

本实验一次回答核心科学问题：
> **将教师替换为已经工作在声呐坐标系下的冻结融合模型 `DA-BLOG(原图清晰声呐 + 清水相机)`，在同一声呐 FPN 网格 $(l, i, j)$ 上对 `SonarAug` 退化声呐学生做“逐格点空间特征 + 类别 logits 一致性蒸馏”，能否在纯声呐推理（零相机、零额外参数）下真正打穿离线蒸馏天花板？**

---

## 二、唯一改动与严格对照设计（`Train1445 / Val1531`，`seed 0–2`）

### 2.1 复用现有已完训资产（零重跑）
- **学生统一初值**：`runs/recording-repartition-5890/assets/yolox_s_coco.pth`（SHA-256 校验，与 `Wave 2` 逐位一致）。
- **声呐退化增强**：100% 复用 `tools/baselines/run_uxo_wave2_sonaraug.py` 中的确定性 `apply_sonar_appearance_aug(raw_bgr, aug_seed)`（$p=0.5$，灰雾/多径条纹/Gamma+散斑三选一或二，固定 `aug_seed = det_int(f"sonar-aug:{seed}:{epoch}:{sid}")`）。
- **既有基线对照（直接复用读数，不重跑）**：
  - `B0-SonarAug`（`runs/uxo-sonar-regime-fusion-lite/wave2/b0-sonaraug/seed{0..2}`）：`Val1531` 3 种子均值 `75.95% AP50`（8 种子 `76.22±3.52% AP50 / 44.41±2.27% mAP`）。
  - `C1-zs-SonarAug`（`runs/uxo-sonar-regime-fusion-lite/wave2/c1-zs-sonaraug/seed{0..2}`）：传统跨坐标系 `Tcam` 蒸馏，`Val1531` 8 种子 `78.35±2.67% AP50 / 45.69±1.72% mAP`。
- **冻结教师权重（直接复用，首尾 SHA-256 校验不变）**：
  - 同种子 `runs/uxo-sonar-regime-fusion-lite/wave2-sonaraug-lite/b0-sonaraug-seed{0..2}`（内含冻结 `B0-SonarAug` + 冻结 `Bcam-deg-regime` + 已训 `DQE-v2` & `BayesianLogOddsGate`）。
  - **关键输入对齐**：教师输入**未加 `SonarAug` 的原图清晰声呐 $I_s^{\text{clean}}$ + 清水光学 $I_c^{d_0}$**；学生输入**同帧加 `SonarAug` 的退化声呐 $I_s^{\text{aug}}$**；若启用随机水平翻转，教师与学生**强制共享同一 `flip_flag`**，确保 FPN 格点 $(l, i, j)$ 逐点精确对齐。

### 2.2 新增 2 臂 × 3 种子 = 6 次运行（严格剥离自蒸馏混杂）

| 臂名 | 冻结教师输入 | 冻结教师模型 | 学生输入 | 唯一变量与检验目的 |
| :--- | :--- | :--- | :--- | :--- |
| **`W5-SelfKD-Spatial`**（反事实对照） | $I_s^{\text{clean}}$（无相机） | 同种子冻结 `B0-SonarAug` | $I_s^{\text{aug}}$ | 剥离“仅靠清晰声呐自蒸馏（Clean→Aug Self-KD）”能贡献多少 |
| **`W5-DABLOG-Spatial`**（主实验臂） | $(I_s^{\text{clean}}, I_c^{d_0})$ | 同种子冻结 `B0-SonarAug + DA-BLOG` | $I_s^{\text{aug}}$ | 在 `W5-SelfKD-Spatial` 基础上仅叠加 `DA-BLOG` 光学翻正后的类别 logits，测量光学语义的净增量 |

---

## 三、同坐标系空间一致性蒸馏损失公式

学生与教师均为同构 `SingleStreamYOLOX`（YOLOX-S，PAFPN 三尺度 $l \in \{P_3, P_4, P_5\}$）：

1. **前景空间权重掩码 $M^{(l)}(i,j)$**：
   $$p_{T,\text{obj}}^{(l)}(i,j) = \sigma\!\left(o_T^{(l)}(i,j)\right), \qquad M^{(l)}(i,j) = p_{T,\text{obj}}^{(l)}(i,j) \cdot \mathbb{I}\!\left[p_{T,\text{obj}}^{(l)}(i,j) \ge 0.10\right] \cdot \mathbb{I}_{\text{valid}}^{(l)}(i,j)$$
   仅在非补边有效区域且教师前景概率 $\ge 0.10$ 的格点上计算蒸馏，避免大面积背景海床稀释梯度；若某帧过阈格点数为 0，则该帧蒸馏项置 0。
2. **逐格点 Z-Score 类别 Logits 蒸馏 $\mathcal{L}_{\text{cls-spatial}}$**：
   对教师类别输出 $\tilde{\mathbf{c}}_T^{(l)}(i,j)$（`W5-DABLOG-Spatial` 取经 `BayesianLogOddsGate` 翻正后的 $\tilde{\mathbf{c}}_T$；`W5-SelfKD-Spatial` 取原始 $\mathbf{c}_T$）与学生类别输出 $\mathbf{c}_S^{(l)}(i,j)$ 分别做逐格点 Z-Score 标准化 $\mathcal{Z}(\cdot)$，以 $\tau_z = 2.0$ 计算前景加权前向 KL 散度：
   $$\mathcal{L}_{\text{cls-spatial}} = \frac{\sum_{l,i,j} M^{(l)}(i,j)\,\tau_z^2\,\text{KL}\!\left(\text{softmax}(\mathcal{Z}(\tilde{\mathbf{c}}_T^{(l)})/\tau_z)\;\|\;\text{softmax}(\mathcal{Z}(\mathbf{c}_S^{(l)})/\tau_z)\right)}{\sum_{l,i,j} M^{(l)}(i,j) + \epsilon}$$
3. **逐格点 FPN 空间激活一致性 $\mathcal{L}_{\text{feat-spatial}}$**：
   在 PAFPN 三尺度特征 $\mathbf{F}_T^{(l)}, \mathbf{F}_S^{(l)}$ 上沿通道 L2 归一化后，仅在前景加权区做逐格点 MSE 对齐（同构网络零投影参数、零推理开销）：
   $$\mathcal{L}_{\text{feat-spatial}} = \frac{\sum_{l,i,j} M^{(l)}(i,j)\,\left\|\hat{\mathbf{F}}_S^{(l)}(i,j) - \hat{\mathbf{F}}_T^{(l)}(i,j)\right\|_2^2}{\sum_{l,i,j} M^{(l)}(i,j) + \epsilon}$$
4. **总损失与训练超参**（全程固定，不在 `Val1531` 调参）：
   $$\mathcal{L}_{\text{Wave5}} = \mathcal{L}_{\text{det}} + 0.25\,\mathcal{L}_{\text{cls-spatial}} + 1.0\,\mathcal{L}_{\text{feat-spatial}}$$
   - `9,050` 步（50 轮，batch 8），AdamW / SGD 与学习率日程完全沿用 `Wave 2`，纯声呐推理结构零改动。

---

## 四、最小代码改动与 5090 托管验收清单

1. **新建 `tools/baselines/run_uxo_wave5_spatial_kd.py`**：
   - 复用 `run_uxo_wave2_sonaraug.py` 的 `apply_sonar_appearance_aug`、数据路径与 `_safe_dl`；
   - 复用 `da_cmold_phase27.py` 的 `DACMOLDLiteModel` 加载冻结教师（每臂首尾校验教师权重 SHA-256 与学生初值 SHA-256）；
   - 新增 `SpatialPairDataset`：同时返回 `(sonar_aug, sonar_clean, cam_d0, targets)` 并强制共享随机水平翻转标志；
   - 新增 `--selftest-only` 4 项前置闸门（教师参数零梯度/零变化、翻转后格点对齐断言、前景掩码非空覆盖率检查、step-0 有限 loss 与非零 KD 梯度范数），写入 `selftest.json`。
2. **新建 `tools/baselines/run_uxo_wave5_5090.sh`**：
   - 2 路并发（`self-kd` 与 `dablog-kd` 各 3 种子串行），预计 RTX 5090 D v2 总耗时约 **1.2 小时**；
   - 严格通过 Windows 持久计划任务（`Register-ScheduledTask` + 末尾 `wait`）启动，禁止裸 `nohup/setsid`。
3. **看板 4 项硬验收（启动汇报前必全过）**：
   - 更新 `dashboard/fusion_camera_probe.py`（同步至 5090）、`dashboard/monitor.py`（注册 `wave5_*` 组与 `9050` 步）与 `dashboard/static/app.js`（确认 `canLink("wave5_...") === true` 并跑 `node --check`）；
   - 重启看板后实测公网 `/api/overview`、逐个 `/api/run?id=<TASK_ID>`（HTTP 200 + 实时步数/GPU/日志）与公网 `/app.js`。
4. **输出目录**：`runs/uxo-sonar-regime-fusion-lite/wave5-spatial-kd/{self-kd,dablog-kd}/seed{0,1,2}/`。

---

## 五、Go / No-Go 判定标准与停止条件

- **主端点**：`Val1531` 纯声呐推理 pooled `AP50`（并列报 `mAP@[.5:.95]`、未见档 `AP50`、`gray_fog` `AP50`）。
- **Go 门槛（扩至 8 种子 + 叠加方向 2 解耦蒸馏做独立 KD 论文）**：
  1. `W5-DABLOG-Spatial` 相对同种子 `B0-SonarAug` 均值净增 **$\ge +1.5$ pp `AP50`**（或 `mAP@[.5:.95]` **3/3 种子为正**且均值 $\ge +1.0$ pp）；
  2. 且 `W5-DABLOG-Spatial − W5-SelfKD-Spatial` 均值 **$\ge +0.5$ pp**（至少 2/3 种子为正），证实增量来自 `DA-BLOG` 光学语义而非单纯自蒸馏。
- **No-Go 止损条件**：
  - 若相对 `B0-SonarAug` 均值 $< +1.0$ pp 或出现 2/3 种子负迁移，立即止损离线蒸馏，保留 3 种子结果登记至 `experiment/results.md`，不再扩种子；
  - 若训练出现 NaN、教师 SHA 变更或 `updates != 9050`，立即停机留证。

---

## 六、与第 2 步的衔接

无论第 1 步是 Go 还是 No-Go，都可无缝衔接 [第 2 步（Wave 6 `Online TTA-KD`）](step2_wave6_dablog_online_tta_kd.md)：
- 若第 1 步 **Go**：可把第 1 步训出的更强纯声呐底座继续套用 `DA-BLOG` 和第 2 步的在线自蒸馏，叠加冲击更高黑水下界；
- 若第 1 步 **No-Go**：直接确立“离线静态蒸馏在跨声呐外观域存在本质天花板”，为第 2 步“测试时在线自蒸馏（`Online TTA-KD`）”提供最硬的反面立论证据。

---

## 七、可直接复制的 Agent 执行提示词

```text
请严格按预登记方案 `experiment/plans/2026_12_18/step1_wave5_spatial_dablog_kd.md` 执行 **Wave 5（同坐标系 `DA-BLOG → SonarAug` 空间一致性蒸馏，3 种子探路）**。

请先阅读：`AGENTS.md`、`handoff.md`、`experiment/plans/2026_12_18/step1_wave5_spatial_dablog_kd.md`，以及参考实现 `tools/baselines/run_uxo_wave2_sonaraug.py`、`tools/baselines/run_uxo_wave2_sonaraug_lite.py` 和 `tools/baselines/da_cmold_phase27.py`。

执行要求与硬红线：
1. 原研究目录只读；全程严禁读取或评测 `Test1449`（`new_test_read == False`）；强制 `UXO_DETERMINISTIC=1`、`num_workers=0, pin_memory=False`。
2. 新建 `tools/baselines/run_uxo_wave5_spatial_kd.py` 实现 `SpatialPairDataset`（确保教师 `sonar_clean + cam_d0` 与学生 `sonar_aug` 共享同一水平翻转标志与缩放网格）、`W5-SelfKD-Spatial`（冻结 `B0-SonarAug`）和 `W5-DABLOG-Spatial`（冻结 `B0-SonarAug + DA-BLOG`）两套空间蒸馏模式（前景掩码 $p_{\text{obj}}\ge 0.10$ + 逐格点 Z-Score KL $\lambda=0.25$ + L2 归一化 FPN 特征对齐 $\lambda=1.0$）。
3. 先跑 `--selftest-only` 通过 4 项数学闸门（教师权重 SHA 零变化、翻转格点对齐断言、前景掩码覆盖率、step-0 有限 loss 与非零 KD 梯度），留证 `runs/uxo-sonar-regime-fusion-lite/wave5-spatial-kd/selftest.json`。
4. 同步代码至 5090 并通过 Windows 持久计划任务（`Register-ScheduledTask` + 末尾 `wait`）以 2 路并发启动 6 组（`self-kd` & `dablog-kd` × `seed 0–2`，9,050 步）。
5. 严格完成 `AGENTS.md` 看板 4 项硬验收（同步 `fusion_camera_probe.py`、注册 `monitor.py`、检查 `app.js` `canLink` + `node --check`，并实测公网 `/api/overview`、逐个 `/api/run?id=...` 和 `/app.js` 全通过）后再向我汇报启动完成。
6. 完训后回收权重与 `Val1531` 结果，按方案第五节计算同种子配对差（vs `B0-SonarAug`、vs `C1-zs-SonarAug`、vs `W5-SelfKD-Spatial`）并给出明确的 Go / No-Go 判定，更新 `experiment/results.md` 与 `handoff.md`。
```
