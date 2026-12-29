# 预登记执行方案：Wave 9 — `SonarAug` 下离线蒸馏 A–E 归因对照（补齐 B、C、E × 8 种子）

> 2026-12-29 补记 · [完训独立复核](../archive/uxo-kd-transfer-audit/wave9/README.md)保留原预登记和执行汇总，补充更正末尾的机制解读。仅替换分类目标仍保留逐帧 objectness。B、C、E 第 10–50 轮全训练匹配格的低 IoU 比例约 0.0195%，不能用子集探针替代。关于教师置信度的因果解释仍待单因素对照。

- **日期**：2026-12-28
- **实验代号**：`Wave 9`（`wave9-kd-controls`）
- **理论与对照设计依据**：[uxo-sonaraug-kd-controls.md](uxo-sonaraug-kd-controls.md) · [已有端点与目标包核验](../archive/uxo-kd-transfer-audit/controls/README.md) · [原 Wave 2D 配方](uxo-sonar-regime-wave2d-sonaraug-kd-8seed.md)
- **执行主机**：远端 RTX 5090 D v2（`/root/wzl/uxo-sonar-regime-fusion-lite`）
- **核心研究问题**：在 `Train1445 / Val1531 + SonarAug (p=0.5)` 跨声呐外观域强基线上，固定声呐硬标签与相机 `objectness` 蒸馏后，当前帧真实配对的相机分类软标签（`D`）相比仅蒸馏 `objectness`（`B`）、同类跨录音均值软标签（`C`）以及同类跨录音一对一置换软标签（`E`），是否带来额外且可归因的检测收益？

---

## 1. 预登记五项冻结决策（2026-12-28 与用户逐项确认）

1. **前置可复现硬闸门**：
   - 在启动 24 组训练前，必须先通过 `--selftest-only` 全部静态检查（4 份输入 SHA-256、B/C/E 缓存构造约束、B 零分类 KD 梯度、B/C/D/E 硬监督与 `objectness` 梯度逐位一致），并在 5090 上用新脚本（开启全部机制探针）实跑 **1 轮（`181` 步）D `seed 0`**，要求 `kd_history["181"]` 4 项读数与历史 12 月 17 日 [Wave 2D D seed0](../../runs/uxo-sonar-regime-fusion-lite/wave2/c1-orig-sonaraug/seed0/status.json)（`loss_obj=0.16446648`, `loss_cls=0.64654499`, `mean_pairs=8.054696`, `active_frac=0.959254`）最大绝对误差 **`< 1e-6`**。若未通过则立即停机排查，不拼接历史 A/D 端点。
2. **零干扰训练期机制探针**：
   - 全部探针在隔离 RNG 状态（保存并恢复 `random / numpy / torch / cuda`）下执行；梯度探针以 `model.eval()` 冻结 BN 统计量且不调用 `opt.step()`，确保对训练轨迹零扰动（由第 1 项 181 步 D 复现闸门直接实证）。
   - **每轮轻量探针（`@torch.no_grad()`）**：在每步匹配格（`pairs > 0`）上记录解码框与 GT 的 IoU 背景误配率（`IoU < 0.50`、`IoU < 0.10`、rank-0 `IoU < 0.50`）以及匹配格与 `SimOTA` 硬监督正样本格的重合率（`simota_pos_overlap`）。
   - **关键轮次梯度探针（第 `1 / 10 / 20 / 30 / 40 / 50` 轮）**：在固定 64 帧未翻转清晰 `Train1445` 探针子集上，计算硬检测监督 `g_det`、`obj-KD` `g_obj`、本臂 `cls-KD` `g_cls_arm` 及同学生输出下 `D / C / E` 三目标的梯度范数（`conv_cls / conv_obj / head / all`）、余弦相似度与目标总变差距离 `TV`。
   - **A–E 末轮横向对齐**：完训后使用同一固定 64 帧探针脚本，对 A、B、C、D、E 全部 40 份第 50 轮权重（及扩展组 `C1-zs-SonarAug` 8 份）补齐同口径末轮探针。
3. **5090 三路并发排程与独立落盘**：
   - 不修改既有 [run_uxo_wave2_sonaraug.py](../../tools/baselines/run_uxo_wave2_sonaraug.py)、[run_uxo_sonar_regime_kd.py](../../tools/baselines/run_uxo_sonar_regime_kd.py)、[rank_kd_runtime.py](../../tools/baselines/rank_kd_runtime.py)。
   - 新建独立脚本 [run_uxo_wave9_kd_controls.py](../../tools/baselines/run_uxo_wave9_kd_controls.py) 与并发脚本 [run_uxo_wave9_kd_controls_5090.sh](../../tools/baselines/run_uxo_wave9_kd_controls_5090.sh)。
   - 3 路按臂并行（总计 24 组 × 9,050 步，约 6 小时，显存约 16 / 24 GB）：
     - Lane B：`b-obj-only` `seed 0..7`（仅 `objectness` 蒸馏，关闭分类 KD 损失，保留 YOLOX 分类硬监督）
     - Lane C：`c-cls-mean` `seed 0..7`（`objectness` + `class-targets.npz` 中同类跨录音同名次平均概率 `C_logits`）
     - Lane E：`e-cls-shuf` `seed 0..7`（`objectness` + `class-targets.npz` 中按种子独立的同类跨录音一对一置换 `E_donor_index[seed]`）
   - 产物落盘：`runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/{b-obj-only,c-cls-mean,e-cls-shuf}/seed{0..7}/`。
   - 看板接入：`wave9_b_obj_s0..7`、`wave9_c_mean_s0..7`、`wave9_e_shuf_s0..7`（全数命中 `app.js` `canLink` 白名单），Windows 持久计划任务 `UXOWave9KDControls_20261228`（`LogonType=S4U`，脚本末尾 `wait`）托管，并通过本机+公网 4 项硬验收。
4. **统计预登记与判读边界（严格沿用 [uxo-sonaraug-kd-controls.md](uxo-sonaraug-kd-controls.md)）**：
   - **唯一主指标**：`Val1531` 整集 `pooled COCOeval mAP@[.5:.95]`（固定第 50 轮 `actual raw` 权重，纯声呐输入）。
   - **唯一主比较**：`D − E`（8 种子逐种子配对差，报 8 对差值、均值、SD、正向种子数与双侧配对 $t$ 95% 区间，`df=7`）。
   - **实际等效界限**：`±1.0` mAP 百分点（仅当 95% 区间完全落入 `[-1.0, +1.0]` 内时方称实际等效；跨零且超出界限记为证据不足）。
   - **预登记次要比较与指标**：`B − A`（H1a）、`D − B`（H1b）、`D − C` & `C − B`（H2）、`E − C`、`D − A`（及 `C1-zs-SonarAug` 扩展组）；指标完整报告 `AP50`、`AP75`、逐类 AP、固定操作点 `0.25`（`R50`、无框帧、达标错类帧、未匹配框）、等召回误报分解（整体 `50%/70%/80%` 与逐类 `50%`，不可达工作点标缺失）及 19 录音逐条剔除敏感性范围。
   - **`Test1449` 绝对隔离**：本轮全程不读取、不推理、不计分任何 `Test1449` 样本（`new_test_read = False`、`source_test_read = False`）。
5. **停止条件与交付**：
   - 任一指纹校验失败、D 181 步误差 `>= 1e-6`、训练中出现 `NaN/Inf`、非零退出、`updates != 9050` 或教师哈希漂移，立即中止对应分支并保留失败证据。
   - 不根据中途验证分数更换组别、增删种子或早停选优；24 组全数跑完即止，使用 [collect_and_summarize_wave9_kd_controls.py](../../tools/analysis/collect_and_summarize_wave9_kd_controls.py) 一键回收权重、核验指纹并生成完整 A–E 归因汇总报告。

---

## 2. 固定输入与文件指纹（已核验）

| 资产 | 路径（工作流内 / 5090） | SHA-256 |
|---|---|---|
| COCO-S 初始化 | `runs/recording-repartition-5890/assets/yolox_s_coco.pth` | `4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760` |
| 冻结相机教师 | `runs/uxo-sonar-regime-fusion-lite/inputs/tcam.pth` | `fb29b3916d13bae2e75cce416cd112769678170d81bd923ef705c590037d58e5` |
| Wave 2 原教师缓存 | `runs/uxo-sonar-regime-fusion-lite/wave2/teacher-cache/tcam-ranked-train1445.pt` | `eda7b7a304c58d3bc98812427850bc2debc01b305eecebcde92dc9175f1286b8` |
| C/E 软目标与置换包 | `experiment/archive/uxo-kd-transfer-audit/controls/class-targets.npz` | `50f66c1e2f0e5b0066f0b1be423202e9d8321e422eb96d708424a1730bdba2dd` |

---

## 3. 完训回收核验与归因结论（2026-12-29 完结，`test_content_read == False`）

- **完整性与零泄漏核验**：全部 24 组新增运行（`B/C/E × seed 0–7`）已在 5090 完训回收本地，全部通过 `raw_sha256`、`updates == 9050`、`deterministic == True`、`teacher_unchanged == True`、`new_test_read == False` 与 `source_test_read == False` 强校验；48 组 `Val1531` 预测本地纯 NumPy COCOeval 复算最大绝对误差 **`2.22×10⁻¹⁶`**；48 份第 50 轮固定 64 帧横向梯度/误配探针已于 5090 运行并回收至 [epoch50_ae_grad_probes.json](../../runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/epoch50_ae_grad_probes.json)。详见 [wave9_ae_val1531_report.md](../../runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/wave9_ae_val1531_report.md) · [wave9_ae_val1531_summary.json](../../runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/wave9_ae_val1531_summary.json) · [fig_wave9_ae_attribution.png](../../runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls/fig_wave9_ae_attribution.png)。
- **主比较判定（`D − E`，`Val1531 pooled mAP@[.5:.95]`，`±1.0` pp 等效界限）**：**`+0.49 pp`（95% CI `[-1.42, +2.41]`，`5/8` 正，LOO-19 `[-0.21, +0.83]`）→ `INCONCLUSIVE_WIDE_CI`**（既未确立真实逐帧对应优于跨录音置换，也未达到 `±1.0` pp 正式等效）。
- **核心归因发现（拆解 `D − A` 的 `+2.65 AP50 / -1.25 AP75 / +0.35 mAP`）**：
  1. 单独 `objectness` 蒸馏（`B − A`）在强基线 `SonarAug` 上未带来 `AP50` 增益或误报减少（`mAP +0.15 [-1.32,+1.62]`，`AP50 -0.74 [-3.13,+1.65]`，逐类 50% 等召回误报 `142.4 → 158.1`）。
  2. 叠加**零逐帧相机对应**的同类跨录音均值分类 KL（`C − B`）即可复现与真实配对分类 KL（`D − B`）几乎一致的 `AP50` 上升、等召回误报大幅压降与 `AP75` 下滑特征（`C − B`: `AP50 +3.29 [+0.44,+6.14] (7/8)`, `AP75 -3.00 [-5.06,-0.94] (1/8)`, `mAP -0.74`；`D − B`: `AP50 +3.39 [+1.21,+5.57] (7/8)`, `AP75 -1.66`, `mAP +0.20`；`D − C` `AP50` 仅差 `+0.10 [-1.27,+1.47]`，未匹配误报 `710.5` vs `708.9`）。
  3. 64 帧探针证实：第 1 轮后背景误配迅速归零（ep1 `44–53%` → ep10–50 **`0.00%`**，`SimOTA` 重合率 `99.4–99.98%`）；且在第 1 轮分类 KD 梯度主导期（`‖g_cls_D‖_all = 29.3–80.8`），`C/E` 与 `D` 的分类梯度余弦高达 **`0.996–0.9996`**（`TV(C,D)=0.00791`），至末轮梯度范数坍塌逾 200 倍至 `0.12–0.31`。说明该配方下的主要 `AP50` 收益与 `AP75` 权衡源于早期类级强置信分类正则效应，而非可靠的逐帧实例对应增量；而 `C1-zs` 通过 Z-Score 去饱和与降低分类权重（`0.25`）避免了 `AP75` 下滑（`mAP 45.69%`, `+1.28 vs A`, `7/8`）。
