# SonarAug 来源与写法核查

2026-12-28 · [实验范围与反例](../../experiment/archive/uxo-sonaraug-paper-review/coverage.md) · [当前稿件 IV-F](../../paper/da_cmold_sonar_regime_manuscript.md#L290)

**建议把 SonarAug 定义为本文的训练配置简称。** 现有资料可证明这些扰动类型有先例，无法证明某篇论文是当时的直接来源，也无法仅靠当前代码排除所有未注明的借鉴。暂时不对三个算子、三类扰动的组合或声学物理模型提出首创主张。

## 从本地记录能追到哪里

- [2026-12-16 计划第 3 节](../../experiment/plans/uxo-sonar-regime-5090-master-plan-20261216.md#L65)把增强写在 SonarAug-KD 实验中，B0-SonarAug 是用来分离蒸馏收益的无教师对照。第 7、8 节才专门验证增强后的融合。第 3 节和 [实现](../../tools/baselines/run_uxo_wave2_sonaraug.py#L26) 未注明这套组合移植自某一篇文献。CMOLD 在[本地 PDF 对应文本](../../ARTIFACTS.md#workflow-local-artifacts)提到用了数据增强，该处没有这套配方。
- 用户说明，最初重点是融合，看到验证和测试表现存在落差后才特别重视增强。文件时间提供补充信息。12 月 16 日计划文件与增强脚本的本机创建时间分别为 02:23、02:38，未增强 Test1449 汇总在 11:11，增强后融合队列脚本创建于 15:09，增强融合记分汇总在 21:50。文件可修改或同步，时间不证明最初构思顺序。不能据此声称所有方案在看到任何测试结果之前就已确定。
- 本次核对了计划、实验登记、当前训练代码、相关工作目录和可检索公开原文。11 月的[本地综述索引](../../ARTIFACTS.md#workflow-local-artifacts)已有 Moore 等的文章，无法据此判定使用过其实现。未找到能指认直接拷贝的引用链。无法从现有资料证实所有历史版本的来源，也未做全网代码克隆鉴定。

## 需要引用或对照的前人工作

| 工作与证据形式 | 可核对的重合点 | 重要区别 |
|---|---|---|
| Peng、Jin、Bian、Cui，DS-SIAUG，Sensors，2024，第 3.1.1 节、表 1。[出版方 HTML](https://www.mdpi.com/1424-8220/24/15/5060/htm) | 学生侧图像扰动同时列出高斯、条纹和乘性散斑三类噪声，三者分别描述为抽取 25% 图像。优先引用。 | 对象为侧扫声呐，结合扩散生成与自训练。本文在前视声呐原图上随机组合图像扰动，采样方式和实现细节不同。 |
| Wang 等，Sonar-based object detection for autonomous underwater vehicles in marine environments，2025，第 4.2 节。[出版方 HTML](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2025.1539371/full) | 在 UATD 多波束前视声呐目标检测中使用亮度变化和加噪。 | 支持说明亮度、噪声是既有训练手段，无法据此复原本项目参数。 |
| 三江学院，CN122888378A，2026-10-09 公开，说明书第 0111、0118 段。[中文公开文本](https://patents.google.com/patent/CN122888378A/zh) | 面向水下 UXO，声呐分支加入乘性散斑和低概率条纹。与本任务重合度高，建议在来源对照中交代。 | 文中噪声服从 Gamma 分布。本文 Gamma 指灰度幂变换，乘子为裁剪高斯。仅核对公开技术描述，不采用该文的样本统计作本项目数据事实。 |
| Moore、Vetaw、Malof，2026。[论文 PDF 第 2–3 页和实验](https://arxiv.org/pdf/2607.23770) · [本地 PDF](../../ARTIFACTS.md#workflow-local-artifacts) | 对比合成孔径声呐识别中的对比度、亮度和散斑扰动，考察跨网络收益。 | 散斑按中值滤波后叠加截断指数扰动实现。非前视声呐检测。[本地下载记录](../../ARTIFACTS.md#workflow-local-artifacts)显示 e-print 仅有 PDF。 |
| Xu、Hou、Ren，PGFDet，2026-12-16 提交。[预印本](https://arxiv.org/abs/2612.26023) · 本地 LaTeX [退化协议](../../ARTIFACTS.md#workflow-local-artifacts)、[训练设置](../../ARTIFACTS.md#workflow-local-artifacts) | 同源 UXO，用含增益变化、散斑、混响、多径等的退化变体训练。 | 在原始距离–波束数组上操作。与本地计划同日，作为相关工作比较，不能据此推定借鉴方向。 |

## 实现与表述

[当前脚本第 26–101 行](../../tools/baselines/run_uxo_wave2_sonaraug.py#L26)对训练声呐图以 0.5 概率触发，均匀抽取 1 或 2 项，无放回且按抽取顺序执行。三项分别是将灰度向常数背景混合并叠加加性高斯噪声、沿图像行或列加入高斯包络调制的正弦亮纹、执行 Gamma 灰度变换并乘以均值为 1 的高斯分布采样后裁剪至 [0.4, 1.8] 的随机数。计划曾提出 Rayleigh/Gamma 散斑，现有实现采用高斯乘子。声呐灰度域的近似扰动不能直接等同于经过声学参数标定的混响、多径或旁瓣仿真。

**正文可用表述**

> 已有研究在声呐目标检测与图像增广中采用了亮度变换、加性噪声、条纹及乘性散斑等扰动（Wang 等，2025，Peng 等，2024）。针对训练录音与留出录音之间的声呐外观差异，本文在训练阶段随机组合背景灰度混合与加噪、局部亮纹以及 Gamma 灰度变换与乘性噪声，记为 SonarAug。该配置用于建立增强后的纯声呐基线。我们进一步考察在此基线上，推理时引入光学类别信息能够带来多少额外收益。

如有明确使用的上游实现，应另列实际代码仓库、版本、文件、修改点及相应署名，不能用事后检索到的相似论文代替真实来源。
