# DA-CMOLD 新方向预研与实验计划：声光物理几何特征与方位保真空间对齐（`da-cmold-spatial-geometry`）

- **立项日期**：2026-12-09
- **文档定位**：供独立新会话直接接手执行的**自包含研究方向与预登记草案**。聚焦「声呐自身的极坐标/波束几何瓶颈」与「免外参标定、零背景泄露的相机→声呐前景空间几何融合」。
- **隔离与并行安全约定（新会话必读）**：
  1. 先按 [`AGENTS.md`](../../ARTIFACTS.md#workflow-local-artifacts) 读完 `AGENTS.md`、[`handoff.md`](../../handoff-2026-12-09.md)、[`experiment/evaluation.md`](../evaluation-2026-12-09.md)、[`experiment/plans/da-cmold-phase25.md`](da-cmold-phase25.md) 与 [`experiment/plans/da-cmold-phase26.md`](da-cmold-phase26.md)；
  2. 原研究目录 `/mnt/d/agent_workspace/水下/声呐目标检测` **严格只读**；**全程严禁读取或评价 `Test885`**（一切选型与消融仅在 6:2:2 的 `Train2655 / Val885` 上进行）；
  3. **严禁修改或覆盖正在运行/已归档的目录与脚本**：不要改动 `runs/da-cmold-phase1/`、`runs/da-cmold-phase2/`、`runs/da-cmold-phase25/`、`runs/da-cmold-phase26/`；本方向新增代码统一写入独立脚本 `tools/baselines/da_cmold_geom.py`，产物统一存入独立目录 `runs/da-cmold-geom/`。

---

## 1. 为什么现有 `Global-FiLM` 涨点见顶？—— 刚查清的三条实测几何真相

在 `Train2655 / Val885`（6:2:2 录音级划分）与阶段 2 / 2.5 / 2.6 实测上，已经定位出限制当前 `mAP@[.5:.95]` 继续上升的三个**物理与几何根因**（均为实测数据，非猜测）：

### 真相 1：分数的真正缺口100%在「高 IoU 框宽度/边界精定位」，不在漏检或认错类
以 `B1-eq (seed 0)` 在 `Val885`（`mAP = 66.13% / AP50 = 97.66% / AP75 = 78.87%`）的 Top-1 预测框与真值框逐帧对比：
- **交并比分布**：`IoU ≥ 0.50` 达 **`97.9%`**，`IoU ≥ 0.75` 达 **`83.2%`**，但到了 `IoU ≥ 0.85` 骤降至 **`54.9%`**，`IoU ≥ 0.90` 仅剩 **`24.7%`**；且 885 帧仅错类 11 帧（`Oracle-Cls` 理论纯改类上限仅 `66.15%`，`+0.02` 点）。
- **四维框误差拆解（归一化到原图宽高）**：
  - 中心方位误差 `|Δcx| / W = 0.0156`（仅约 **2.0 个波束**）；
  - 中心距离误差 `|Δcy| / H = 0.0102`（仅约 **1.0%**）；
  - **横向波束宽度误差 `|Δw| / W = 0.0386`（高达 ~4.9 个波束，是中心误差的 2.5 倍，头号丢分元凶！）**；
  - 径向距离跨度误差 `|Δh| / H = 0.0220`（第二号丢分元凶）。

### 真相 2：当前各向同性 `letterbox(640×640)` 严重压扁了声呐的 128 波束方位轴
6:2:2 数据集中的声呐图是 **ARIS 原始极坐标栅格**（横轴固定 `W = 128` 波束，纵轴随量程窗口有 4 种高度 `H ∈ {441, 603, 771, 780}`，纵横比 `1 : 3.4` 至 `1 : 6.1`）。
当按常规等比例 `letterbox_bgr(img, 640)` 缩放到 `640×640` 时：
- `(128 × 441)` 帧变成有效区 **`186 × 640`**（`70.9%` 面积是值为 114 的灰色死补边，`P3/P4/P5` 横向仅 `23.2 / 11.6 / 5.8` 个特征格）；
- `(128 × 780)` 帧（占 `Val885` 的 `27.2%`、`Train2655` 的 `28.8%`）更是被横向压扁到 **`105 × 640`**（**`83.6%` 面积全是死补边**，`128` 个波束被反向压缩成 `105` 像素，导致 YOLOX 的 `P3 / P4 / P5` 在整个声呐水平视场上仅剩 **`13.1 / 6.6 / 3.3` 个特征格**！）。
- 在整个水平方向只有 6~13 个特征格的分辨率下，要让检测头把波束宽度 `w` 回归到 `IoU ≥ 0.85~0.95`（容差 `< 1.5` 波束），本身就被特征图采样率卡了脖子；且不同 `H`（441 vs 780）在等高缩放后**单像素代表的物理距离尺度不一致**，普通平移不变卷积无从知晓。

### 真相 3：相机与声呐之间存在强前景几何相关性，但绝不能用“整图特征池化 / 全图无约束交叉注意力”
1. **文献坐标锚点（[`RSFusionDet`](../../ARTIFACTS.md#workflow-local-artifacts) 原文事实）**：即使用双 ResNet-50 + 双 DINO（98M 参数）做全图多尺度可变形交叉注意力 `CAFusion`，在无外参标定下声呐端融合增益实测也是 **`+1.0 ~ +1.5 AP`**（插在 `YOLOX-L` 上为 **`+1.3 AP`**），且不具备浑水退化止损能力。
2. **跨录音背景纹理泄露教训（[`da-cmold-phase26.md`](da-cmold-phase26.md) `seed 1` 实证）**：在 6:2:2 `recording-level split` 下，相机画面 95% 面积是水箱壁/底背景；整图池化或全图无掩码 Cross-Attention 极易记住训练集水箱背景纹理，在未见录音上引发负迁移。
3. **但纯前景框的跨模态几何相关性在 `Train2655 → Val885` 上跨录音高度成立（刚实测验证！）**：
   - **目标宽度强相关**：相机框归一化宽度 `cam_w` 与声呐框归一化波束宽度 `son_w` 的皮尔逊相关系数高达 **`r = +0.789`**！仅用 `Train2655` 拟合二阶多项式几何映射，在**完全未见录音的 `Val885`** 上预测 `son_w` 的决定系数达 **`R² = +0.422`**——恰好直击声呐头号定位误差 `Δw`！
   - **水平方位镜像对应**：相机水平中心 `cam_cx` 与声呐波束中心 `son_theta` 相关系数 **`r = -0.416`**（注意负号：原始 ARIS 波束编号与相机左右呈**水平镜像翻转关系**，即 $1 - u_c \leftrightarrow \theta_s$！）；
   - **视觉高度与声呐距离负相关**：相机框高度 `cam_h` 与声呐距离 `son_r` 相关系数 **`r = -0.466`**（近大远小透视律）。

---

## 2. 核心可行路线：两步递进（先修声呐极坐标几何底座，再做前景几何引导空间融合）

本路线同时服务**纯声呐部署（含 `dinf` 极浑水下界）**与**双模态动态融合（`d0–d4 / cast`）**，且参数极轻、推理保持 `>50 FPS`。

### 阶段 G0（15 分钟零训练诊断，立项必做，先看清天花板）
在写任何新训练代码前，基于现有已完训的 `B0` 与 `B1` 在 `Val885` 上的预测 JSON 跑一次**几何误差与 Oracle 替换诊断**（输出 `runs/da-cmold-geom/g0_diagnostics.json`）：
1. 按声呐原图高度 `H ∈ {441, 603, 780}` 分组统计 `mAP / AP75 / AP85 / |Δw|`，验证 `H=780`（`nw=105`）是否显著差于 `H=441`（`nw=186`）；
2. **反事实几何上界测试（TIDE 式单分量替换）**：在固定预测框其他分量不变时，分别将 `cx`、`cy`、`w`、`h` 单独替换为真值（以及将 `w` 单独替换为由 `Train2655` 相机框拟合出的几何先验 $\hat{w}_s(g_{\text{cam}})$ 与声呐预测的加权组合），直接量化修好 `w` 和 `h` 各自能释放多少 `mAP` 与 `AP75/AP85`。

---

### 阶段 G1（单流声呐物理几何增强：各向异性方位保真 + 极坐标 CoordConv）
> **优势**：零相机推理开销，**直接抬高纯声呐基线与双流模型的 `dinf` 极浑水硬下界**！

1. **改进 1A：各向异性方位保真输入（`Anisotropic Azimuth-Preserving Resize`，如 `W_in = 384, H_in = 640`）**
   - 不再用把 `128×780` 压成 `105×640` 补 535 列灰边的各向同性缩放，而是将横轴（128 波束）独立放大 3 倍固定至 `W_in = 384`（`P3 / P4 / P5` 横向特征格从 `13.1 / 6.6 / 3.3` 跃升 3 倍至 **`48 / 24 / 12` 格**！），纵轴按距离比例缩放补齐至 `H_in = 640`；
   - **算力反而更省**：`384 × 640` 总像素数比 `640 × 640` **少 40%**，无死补边浪费，推理更快！
   - **严格同口径评测**：训练时框标签按各自 `(scale_x, scale_y)` 变换，**验证评测时严格按 `(1/scale_x, 1/scale_y)` 还原回原始 `128 × H` 像素坐标系，与 `B0 / B1` 在同一份未改动的 `sonar_val_coco.json` 上评测**（100% 公平可比！）。
2. **改进 1B：显式极坐标与量程尺度编码（`Polar & Range-Scale CoordConv`）**
   - 标准卷积对极坐标位置盲视（不知道某格位于边缘波束还是中心波束，也不知道当前帧是 `H=441` 还是 `H=780` 量程窗）。
   - 在颈部（`YOLOXPAFPN` 输出的 3 个尺度 `P3/P4/P5`）用零初始化 `1×1 Conv` 注入 3 个归一化物理几何通道：
     $$\bm{G}_{\text{polar}}(i,j) = \big[\theta_{\text{norm}}(j)\in[-1,1],\;\; r_{\text{idx}}(i)=\tfrac{y_{\text{orig}}}{780.0},\;\; s_H=\tfrac{H_{\text{orig}}}{780.0}\big]$$
     既保持 `COCO-S` 第一层输入三通道预训练权重完好无损，又让定位头显式感知波束角位置与真实采样深度窗。
3. **对照设计（控制唯一变量）**：
   - `G1-B0-aniso`：相对 `B0` 仅改 `384×640` 各向异性方位保真输入；
   - `G1-B0-polar`：在 `G1-B0-aniso` 上加颈部 3 通道极坐标编码；
   - `G1-B1-polar`：在胜出几何底座上接入路径 A 去饱和 Z-score CMOLD（建议配合 `da-cmold-phase26` 的 15 轮定位预热 `--kd-warmup-start 15 --kd-warmup-end 25`，保证多 seed 极低方差）。

---

### 阶段 G2（跨模态前景几何引导空间融合：`FG-GeoFusion`，免外参 + 零背景泄露）
> **设计铁律**：吸取 `RSFusionDet` 的空间位置对齐思想，同时彻底规避全图注意力的**水箱背景纹理泄露**与**无浑水止损**两大软肋。

1. **Step 1 — 只抽相机“前景几何 + 语义令牌”（彻底砍掉 95% 水箱背景像素）**：
   - 从冻结退化增强相机前端 `Bcam-deg`（教师端用 `Bcam-M`）的检测头中，只选取 `obj_prob` 最高的 **Top-$K$（如 $K=5$）前景候选格点**（不读取全图背景特征！）；
   - 每个前景候选仅携带两部分**背景无关**的信息：
     - **显式镜像几何描述子**（8 维）：
       $$\bm{g}_c^{(k)} = \big[1 - u_c,\;\; v_c,\;\; w_c,\;\; h_c,\;\; \sqrt{w_c h_c},\;\; \tfrac{1}{\max(\sqrt{w_c h_c}, 0.05)},\;\; p_{\text{obj}}^{(k)}\big]$$
       （显式写入 $1 - u_c$ 修正 ARIS 水平镜像关系！）；
     - **纯语义类别概率分布**（3 维）：$\bm{p}_{\text{cls}}^{(k)} \in \Delta^2$。
2. **Step 2 — 弱几何先验投影到声呐极坐标热区 $(\hat{\theta}_s, \hat{r}_s, \hat{w}_s, \hat{h}_s)$**：
   - 用一个极轻量的 2 层几何 MLP（可用 `Train2655` 真值框对预拟合初始化，再端到端微调）将 $\bm{g}_c^{(k)}$ 映射为声呐极坐标空间上的**预测落点与尺度分布** $(\hat{\theta}_s^{(k)}, \hat{r}_s^{(k)}, \hat{w}_s^{(k)}, \hat{h}_s^{(k)})$ 及不确定度 $(\sigma_\theta^{(k)}, \sigma_r^{(k)})$（训练期可加平滑 L1 辅助几何监督 $\mathcal{L}_{\text{geo}}$，仅在配对框上计算，推理期零额外输入！）；
   - 在声呐 `P3/P4/P5` 特征网格 $(r_i, \theta_j)$ 上生成**软高斯空间注意力掩码**：
     $$M^{(k)}(i, j) = p_{\text{obj}}^{(k)} \cdot \exp\!\left(-\frac{(\theta_j - \hat{\theta}_s^{(k)})^2}{2(\sigma_\theta^{(k)})^2} - \frac{(r_i - \hat{r}_s^{(k)})^2}{2(\sigma_r^{(k)})^2}\right)$$
3. **Step 3 — `DQE-v2` 门控下的局部空间尺度调制（专攻 `Δw / Δh` 高 IoU 定位）**：
   - 将每个声呐格点 $(i, j)$ 聚合到的相机几何-语义提示 $[\hat{w}_s(i,j), \hat{h}_s(i,j), \bar{\bm{p}}_{\text{cls}}(i,j), M_{\max}(i,j)]$（总共仅 6 维纯几何+类别量，**0 维背景纹理特征**！），经零初始化有界残差 `SpatialGeoFiLM` 调制该格点的声呐颈部特征：
     $$\tilde{F}_s(i,j) = F_s(i,j)\odot\big(1 + 0.25\,g_{\text{eff}}\,\tanh(\Delta\gamma(i,j))\big) + 0.25\,g_{\text{eff}}\,\tanh(\Delta\beta(i,j))$$
   - **四重物理保证**：
     1. **真空间对齐**：相机大目标（`cam_w` 大）直接在声呐对应方位扇区给出宽波束跨度 $\hat{w}_s$ 提示，精准修复 `Global-FiLM` 做不到的局部框宽度回归；
     2. **零背景纹理泄露**：输入只含前景框坐标尺度与 3 类概率，换任何未见水箱背景完全不变；
     3. **`dinf` 与 OOD 噪点数学零毒害**：外层乘以 `DQE-v2` 的 $g_{\text{eff}}$，当 `dinf`、`camera_valid=False` 或高频海洋雪噪点（`cam_max_obj ≤ 0.05`）时 $g_{\text{eff}} \equiv 0$，精确退化为纯声呐底座（`diff == 0.0`）；
     4. **极速轻量**：新增参数 `< 50K`（比 `Global-FiLM` 的 `250K` 还小 5 倍！），端到端保持 `> 60 FPS`。

---

## 3. 定量验收闸门与诚实停止条件

遵循 `AGENTS.md` 第 9、10 条，逐步验证、不有效不往下堆复杂度：

| 阶段 | 对照基线（同 seed `Val885`） | 通过闸门 | 停止 / 回退条件 |
|---|---|---|---|
| **G0 零训练诊断** | `B0 / B1` 既有预测 JSON | 明确输出 `H=441/603/780` 分层误差与 `cx/cy/w/h` 单分量 Oracle 上界表 | 若 `w/h` 几何替换上界 `< +0.5 mAP`，需先核查声呐真值框本身的标注噪声边界 |
| **G1 声呐几何底座** | 同 seed `B0`（`63.53%`）与 `B1-warm` | `G1-B0` 相对 `B0` 在 `Val885` 提升 **`≥ +0.8 mAP` 或 `≥ +1.2 AP75`**（尤其 `H=780` 子集显著改善） | 若 `384×640` 各向异性输入在 `Val885` 不涨或掉点，立即保留记录并停止 G1A，单独测原始比例下的 `Polar CoordConv` |
| **G2 前景几何融合** | 同底座 `G1-B1` 与无空间坐标融合（`Global-FiLM / SGF`） | ① `dinf` 误差严格 `0.00`；<br>② 3 档 OOD 压力测试零毒害；<br>③ 在 `d0–d2` 上 `mAP` 与 `AP75/AP85` 稳定超越无空间坐标的全局融合，且未见录音无倒挂；<br>④ 过关后补齐 `seed 0, 1, 2` 报 `mean ± std` | 若空间几何注意力相对纯前景全局融合增益 `< +0.2 mAP`，则如实登记为“无外参弱几何信息已被蒸馏+全局门控饱和吸收”的扎实边界消融结论 |

---

## 4. 新会话启动必读文献清单（本仓均已有原文/笔记）

1. **免标定声光空间融合基准与真实涨点区间（`+1.0~1.5 AP`）**：
   - [`related_work/papers/rsfusiondet/learning/cafusion-explained.md`](../../ARTIFACTS.md#workflow-local-artifacts)
   - [`related_work/papers/rsfusiondet/learning/rsfusiondet-walkthrough.md`](../../ARTIFACTS.md#workflow-local-artifacts)
2. **前视声呐球坐标投影、波束几何与标定边界**：
   - [`related_work/notes/sonar-projection-3d-box.md`](../../ARTIFACTS.md#workflow-local-artifacts)
   - [`related_work/notes/sonar-projection-reproduction-use.md`](../../ARTIFACTS.md#workflow-local-artifacts)
   - [`related_work/notes/calibration-tools.md`](../../ARTIFACTS.md#workflow-local-artifacts)
   - [`tools/annotation/check_official_sonar_coordinates.py`](../../tools/annotation/check_official_sonar_coordinates.py)
3. **当前 DA-CMOLD 代码基座与跨录音背景泄露教训**：
   - [`tools/baselines/da_cmold_phase25.py`](../../tools/baselines/da_cmold_phase25.py)
   - [`experiment/plans/da-cmold-phase26.md`](da-cmold-phase26.md)
