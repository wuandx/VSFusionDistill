# 预登记：Wave 7 · `SonarAug` 边界审计（验证 1 物理子项消融 + 验证 2a 原 6:2:2 划分 + 验证 2b 外部 RGBS50 划分，2026-12-27）

> **状态**：已立项（用户于 2026-12-27 拍板全部执行）。
> **绝对红线**：
> 1. **零测试集接触**：本波次全部训练与评测仅使用冻结 `Train / Val`（`Train1445 / Val1531`、`Train2655 / Val885`、`RGBS50 Train19021 / Val6518`），严禁读取 `Test1449`、`Test885` 或 `Test6382`（所有产物强制记录 `test_content_read = False`）。
> 2. **严禁向 5090 传输 RGBS50 图像**：`Wave 7A`（验证 1）与 `Wave 7B`（验证 2a）在远端 RTX 5090 D v2（仅用已有 UXO 数据）执行；`Wave 7C`（验证 2b）全程在本机 WSL RTX 5060 Ti 执行。
> 3. **原研究目录只读、历史产物零覆盖**：全部输出写入独立新目录 `runs/uxo-sonar-regime-fusion-lite/wave7-sonaraug-audit/` 与 `runs/rgbs50-c2kd/A0-SonarAug-s11/`。

---

## 1. 研究目的

此前在 UXO 跨声呐外观域划分（`Train1445 / Val1531 / Test1449`）上，训练期施加物理声学外观退化增强 `SonarAug` 将纯声呐检测器从 `46.22% / 32.87%` 抬升至 `76.22% / 65.67% AP50`（`+30.00 / +32.80 pp`）。但 `recordings.csv` 核查显示 `Train1445` 刻意不含 `gray_fog` 与条纹档，而 `Val1531` 与 `Test1449` 中 `gray_fog` 分别占 `32.8%` 与 `54.4%`。为客观界定 `SonarAug` 的真实贡献——避免在以退化感知融合 `DA-BLOG` 为绝对主角的论文中夸大 `SonarAug` 创新性或引发审稿人“inverse-crime / 划分红利”质疑，本波次设计三项互补实验：

1. **Wave 7A（验证 1 · 物理子项消融与通用增强对照）**：拆解 `SonarAug` 的 `+30 pp` 收益中，有多少来自与缺失外观档直接对应的灰雾/条纹项（域匹配红利），又有多少来自不含灰雾/条纹的 `Gamma + 散斑` 项对未建模域（如 `floor_ellipse`）的通用声学泛化，并对照普通非声学图像扰动。
2. **Wave 7B（验证 2a · UXO 非跨外观域 6:2:2 划分 `Train2655 / Val885`）**：在训练与验证共享外观域的常规划分上，同卡同确定性检验 `B0-622-SonarAug − B0-622` 是否还有收益或是否损伤精细定位（`mAP@[.5:.95] / AP75`）。
3. **Wave 7C（验证 2b · 外部 7 类 `RGBS50` 划分 `Train19021 / Val6518`）**：在未按外观档人为剔除的真实 7 类多目标长视频流数据集上，同机同种子单变量对比 `A0-SonarAug-s11` vs 已有 `A0-s11`，检验 `SonarAug` 的跨数据集泛化边界。

---

## 2. 实验配置、唯一改动与对照

### A. Wave 7A（验证 1 · `Train1445 / Val1531`，5090 D v2，3 种子 `seed 0–2`）

- **固定不变项**：YOLOX-S（`yolox_s_coco.pth` 同 SHA-256 初值）、`UXO_DETERMINISTIC=1`、50 轮 / `9,050` 步、`batch=8`、`use_flip=True`、`num_workers=0, pin_memory=False`、`p=0.5` 确定性触发、原图 `Val1531` pooled COCOeval（`score ≥ 0.01, NMS 0.65, maxDets 100`）。
- **既有对照**：无增广 `B0`（`seed 0–2` `Val1531 AP50 51.64%`）与完整 3 项 `B0-SonarAug`（`wave2/b0-sonaraug`，`seed 0–2` `75.95%`）。
- **唯一改动（4 个新增消融臂 × 3 种子 = 12 组）**：
  1. `only-fog`：仅加性灰雾混响背景（与原 `SonarAug op==0` 同参数：`gamma ∈ [0.15, 0.55], mu_fog ∈ [0.35, 0.65], sigma ∈ [0.01, 0.04]`）；
  2. `only-stripe`：仅局部正弦多径/旁瓣条纹（与原 `SonarAug op==1` 同参数：`amp ∈ [0.05, 0.25], freq ∈ [1.5, 5.0]`）；
  3. `only-gamma-speckle`：仅 Gamma 对比度拉伸（`[0.6, 1.8]`）+ 乘性散斑（`std ∈ [0.05, 0.18]`），**完全不含灰雾与条纹**；
  4. `generic-aug`：通用非声学图像增强对照（`p=0.5` 随机选 1–2 项：线性亮度/对比度 `α ∈ [0.7, 1.3], β ∈ [-0.15, 0.15]`、加性零均值高斯噪声 `σ ∈ [0.02, 0.08]`、轻量高斯模糊 `k ∈ {3, 5}`）。
- **细粒度评价**：除总体 `Val1531 AP50 / mAP / AP75` 外，必报逐外观档（`seen / unseen / gray_fog / floor_ellipse / fence_stripe / multipath_stripe / heavy_stripe`）`AP50` 拆解。

### B. Wave 7B（验证 2a · UXO 原 6:2:2 `Train2655 / Val885`，5090 D v2，3 种子 `seed 0–2`）

- **固定不变项**：YOLOX-S（同 `yolox_s_coco.pth`）、`UXO_DETERMINISTIC=1`、50 轮 / `16,600` 步、`batch=8`、`use_flip=True`、`lr=0.00125` 余弦退火、`num_workers=0, pin_memory=False`，原图 `Val885` pooled COCOeval。
- **唯一改动（2 臂 × 3 种子 = 6 组，同 5090 严格消除设备混杂）**：
  1. `b0-622`：无声学增广纯声呐基线；
  2. `b0-622-sonaraug`：仅在训练期叠加与 Wave 2 逐像素一致的完整 `apply_sonar_appearance_aug(p=0.5)`。
- **并行排程（5090 三路精确等载：每路精确 `69,400` 步）**：
  - Lane 1：`only-fog:0,1,2` + `only-gamma-speckle:0` + `b0-622:0,1`
  - Lane 2：`only-stripe:0,1,2` + `only-gamma-speckle:1` + `b0-622:2` + `b0-622-sonaraug:0`
  - Lane 3：`generic-aug:0,1,2` + `only-gamma-speckle:2` + `b0-622-sonaraug:1,2`

### C. Wave 7C（验证 2b · 外部 `RGBS50` 7 类 `Train19021 / Val6518`，本机 WSL RTX 5060 Ti，单种子 `s11` 探路）

- **固定不变项**：完全复用冻结清单 `DataSet/sources/rgbs50/{train,val}.jsonl`（校验 `FREEZE` SHA-256）、完全复用 `runs/rgbs50-c2kd/init/sonar11.pt`（核验与 `A0-s11/summary.json["initial"]` 逐位一致）、完全复用 `A0` 超参（20 轮 / `47,560` 步、`batch=8`、`seed=11`、`lr=0.00125`、`input_format='bgr255'`、`flip=True`、`bf16=True`、`RGBS50_WORKER_CAP=2`、`LitterDetector.cpu_nms=True`）。
- **既有同机同种子对照**：已有 `runs/rgbs50-c2kd/A0-s11`（`Val6518`: `mAP 10.55% / AP50 22.88% / AP75 8.76%`）。
- **唯一改动（1 组）**：`A0-SonarAug-s11` —— 仅在训练期 `bgr255` 解码后、letterbox 前对声呐图像施加与 Wave 2 逐像素一致的确定性 `apply_sonar_appearance_aug(p=0.5)`；验证集严格零增广。

---

## 3. 前置自检闸门与停止条件

1. **前置自检（`--selftest-only` 必过）**：
   - `Wave 7A/7B`：`full-sonaraug` 与 `run_uxo_wave2_sonaraug.apply_sonar_appearance_aug` 逐像素最大误差 `0.0`；4 个消融算子确定性可复现、不修改 GT 框、验证集恒等零增广；`Train1445/Val1531` 与 `Train2655/Val885` 录音与样本交集均为 `0`。
   - `Wave 7C`：`FREEZE` 与 4 个 manifest SHA-256 核验通过；`sonar11.pt` 与 `A0-s11` 初始哈希一致；训练增广与 `apply_sonar_appearance_aug` 逐像素一致；`val.jsonl` 经 `SonarAugLitterPairs` 解码与原 `LitterPairs` 逐像素误差 `0.0`。
2. **判定与论文口径规则**：
   - **Wave 7A**：若 `only-fog` 独自贡献大部分 `gray_fog` 抬升、而 `only-gamma-speckle` 在未建模域（如 `floor_ellipse`）上亦显著高于 `B0` 且优于 `generic-aug`，则在论文中如实区分“特定退化覆盖收益”与“通用声学不变性收益”；若收益几乎全部由 `only-fog` 主导，则如实说明 `SonarAug` 的主要作用是修补跨外观域划分中的低对比度混响缺口，绝不将其夸大为核心算法创新。
   - **Wave 7B**：按同卡 3 种子配对差 `B0-622-SonarAug − B0-622`（`Val885 mAP / AP50`）如实报告常规划分下的收益或代价。
   - **Wave 7C**：单种子 `s11` 探路结束后，仅当 `mAP >= +1.0 pp` 或 `AP50 >= +2.0 pp` 且用户同意时才考虑扩至 `s23/s37`；否则停在单种子探路并如实汇报跨数据集边界。
3. **停止与异常处理**：任一任务出现非有限损失、自检失败、或写入损坏立即终止并保留现场日志；全部训练均通过防中断托管（5090 Windows 持久计划任务 + 本机 `systemd-run --user`）运行并接入公网看板验收。
