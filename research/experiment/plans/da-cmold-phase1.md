# DA-CMOLD 阶段 1 预登记协议（`da-cmold-phase1`）

- **立项日期**：2026-12-08
- **主计划依据**：[turbidity-aware-fusion-cmold-plan.md](turbidity-aware-fusion-cmold-plan.md) 阶段 1
- **输出根目录**：`runs/da-cmold-phase1/`
- **数据平台**：6:2:2 录音级双端配对（`DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/`），固定 `Train2655`（32 录音）训练、`Val885`（11 录音）全 7 档浊度谱评价。**本阶段严禁读取或评价 `Test885`**。
- **硬件与复现环境**：本机单卡 `RTX 5060 Ti 16GB`（PyTorch 2.7.1+cu128，FP32，seed 0），全 5 臂同卡同初始化同口径，保证严格同卡因果对比；原研究目录 `/mnt/d/agent_workspace/水下/声呐目标检测` 保持只读。

## 1. 目的

1. 验证退化增强光学分支 `Bcam-deg`（YOLOX-S）能否大幅缓解清晰相机在 `d2–d3` 浑浊与 `cast` 纯偏色下的误判与崩盘（阶段 0 清晰 `Bcam-M` 在 `d3` 仅 `16.07%` 且产生 278 帧高分错类，`cast` 产生 161 帧错类），同时顺带实测退化增强对相机训练集 logit 饱和度的缓解效果。
2. 在**同一退化增强光学分支 `Bcam-deg` + 同一纯声呐基线 `B0`** 上，构建公平的非深度学习规则基线 `F-Rule`（`Rule-Fixed / Rule-Hard / Rule-IQM / Rule-DCP`），并与两个学习式动态融合结构 `F-Learn-L2`（DQE + TADF 决策级动态融合）和 `F-Learn-Full`（再加 Global-FiLM 特征级门控调制）做严格单变量对照。
3. 通过融合活性闸门、零互毒害闸门与剪枝判定，为阶段 2 特权蒸馏选定最终动态融合学生主干。

## 2. 物理诚实设计修正（基于 12-05 方向审计）

- 依据 [geometry-audit/README.md](../archive/cmold-2077-paper-alignment/geometry-audit/README.md)，原生矩形声呐（`128×441`）与 GoPro RGB（`640×360`）之间**不存在一致的横向左右对齐**（多数录音呈负相关）。因此阶段 1 的模块 2 严格采用**空间错位不变的全局门控特征调制（Global-FiLM）**，不做未经标定的逐像素或逐列方位对齐。
- 为防止旧 E11 `CrossAttnFusion` 因 `B0` 在训练集近乎零错类而出现融合惰性，阶段 1 融合训练同时引入：
  1. **相机端随机浊度退化 + 20% `dinf` 模态丢弃**（迫使 DQE 在 `d4/dinf` 关停相机保护声呐，在 `cast` 保持高门控）；
  2. **声呐端对称扰动（35% 概率在清晰/中度浑浊相机样本上施加轻量声呐散斑噪声与类置信衰减）**（迫使 TADF 与 Global-FiLM 真正学会利用相机语义证据）。

## 3. 实验臂与唯一改动

所有基座检测器统一采用 COCO-S 预训练权重（`runs/recording-repartition-5890/assets/yolox_s_coco.pth`，仅加载 `backbone.` 与 `neck.`，3 类 `YOLOXHead` 随机初始化），640×640 等比右下补 114，BGR 0–255，SGD（`lr=0.00125 → 0.0000625` 余弦，momentum 0.9，Nesterov，wd 5e-4，norm/bias 不衰减，grad clip 35），batch 8，seed 0，50 轮（16,600 步），固定末轮 `actual raw` 评测。

| 臂名 | 目录 | 唯一改动 | 对照对象 |
|---|---|---|---|
| **B0** | `runs/da-cmold-phase1/b0-sonar/` | 同卡 6:2:2 纯声呐 YOLOX-S（含 `SonarMirror` p=0.5 水平翻转） | 全退化谱单模态下界，同时作为融合声呐主干 |
| **Bcam-deg** | `runs/da-cmold-phase1/bcam-deg/` | 相机 YOLOX-S，训练按 `(sample_id, epoch)` 确定性采样浊度 `d0(20%)/d1(15%)/d2(20%)/d3(20%)/d4(10%)/cast(15%)` + 水平翻转 p=0.5 | 对比阶段 0 清晰 `Bcam-M` 在 7 档退化谱上的表现 |
| **F-Rule** | `runs/da-cmold-phase1/f-rule/` | 零训练：将阶段 0 四种非深度学习规则（`Fixed/Hard/IQM/DCP`）接到同卡 `B0 + Bcam-deg` 上 | 公平的非深度学习动态调权基线 |
| **F-Learn-L2** | `runs/da-cmold-phase1/f-learn-l2/` | 冻结 `B0` 与 `Bcam-deg`，只训练 **DQE（模块 1）+ TADF 可学习动态决策融合（模块 3）**，20 轮 | 对比 `B0` 与 `F-Rule`；验证纯决策级动态门控能否无损保底 `dinf` 并击败规则 |
| **F-Learn-Full** | `runs/da-cmold-phase1/f-learn-full/` | 在 `F-Learn-L2` 基础上加入 **Global-FiLM（模块 2）**，联合微调 DQE + Global-FiLM + TADF + 声呐 neck/head（neck/head 用 0.1× LR），20 轮 | 对比 `F-Learn-L2`；验证全局特征调制能否突破决策级上界、提升定位 AP75 |

## 4. 前置工程闸门（正式训练前必过）

1. **数学零毒害单元测试**：`camera_valid=False` 或全零输入 `dinf` 时，`F-Learn-L2` 与 `F-Learn-Full` 输出与纯声呐分支最大绝对误差 `< 1e-6`。
2. **真实数据前反向冒烟**：在真实 6:2:2 批次上完成前向与反传，验证损失有限且 DQE、Global-FiLM、TADF 全部参数梯度非零、无 NaN。

## 5. 判定标准与停止/剪枝条件（在 `Val885` 7 档退化谱上判定）

- **退化协议**：与阶段 0 完全一致，确定性生成 `Val885` 的 `d0, d1, d2, d3, d4, dinf, cast`（`seed=0`，`BGR -> RGB -> degrade_camera -> BGR`）。
- **硬门 1（融合活性）**：
  - `g_cam` 均值在 `d0 > d1 > d2 > d3 > d4 > dinf=0` 严格单调递减；
  - 纯偏色保持率 `|g_cam(cast) - g_cam(d0)| < 0.15`；
  - `F-Learn` 在 `d0` 的 `mAP` 高于 `dinf`（或显著正活性，且在声呐困难子集/类别纠错上可验证有效）。
- **硬门 2（极浑水零伤害）**：`F-Learn` 在 `dinf` 与 `d4` 上均不低于 `B0` 超过 `0.5` 个百分点（`F-Learn-L2` 在 `dinf` 数学上与 `B0` 误差为 `0.00`）。
- **主判据（击败非深度学习规则）**：在中间浑浊区 `d1:d3` 均值与全谱 `d0:dinf` 均值上，`F-Learn` 均高于 `F-Rule` 全部四种非深度学习规则及 `B0`。
- **剪枝条件（`F-Learn-Full` vs `F-Learn-L2`）**：若 `F-Learn-Full` 相对 `F-Learn-L2` 的全谱均值增益 `< +0.3` mAP 或拖累 `dinf` 超过 `0.5` 点，则果断剪掉模块 2，以更轻更稳的 `F-Learn-L2` 作为阶段 2 学生主干。
- **停止条件**：若 `Bcam-deg` 在 `d3` 仍无法明显优于清晰 `Bcam-M`（`16.07%`），或 `F-Learn` 门控未通过单调性/偏色不变性闸门，立即停止并诊断，不盲目进入阶段 2。
