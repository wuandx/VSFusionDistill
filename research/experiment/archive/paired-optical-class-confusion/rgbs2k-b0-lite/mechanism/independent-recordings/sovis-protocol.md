# SOVIS 独立录音位置关联检验

状态为后续协议草案。本轮限定于冻结的 RGBS2K 官方 Train 派生数据，SOVIS 样本未读取，本检验未执行。以下条款仅描述后续可独立执行的设计。

检验对象是 RGBS2K 既有声呐框中心到光学框中心的映射。只评价框的实例对应，鱼不合并到原有十类，不训练模型，不计算检测 AP。

1. 固定数据源为 SOVIS 官方修订 `559ca7cd4ec2e073f415bd45b458ea7d11d23be1` 的 `data/fish/train.parquet`。只处理 `2024-07-09_17-04-02` 录音，核对实际 session、site、时间、segment 和帧 ID。使用该修订的说明、作者扇形成像几何与波束角度表。如需核实非同步标注 ping 的尺度，只核实本录音中训练帧记录的该 ping 元数据。所有可识别信息均来自公开训练录音。
2. 阳性是同一条 `fish_boxes` 记录中的有效相机框与人工标注或跟踪的声呐框。接受人工确认的相机候选框，与手画框分别计数。主分析要求标注 ping ID 精确等于同步 ping ID。敏感性分析采用作者给出的标注 ping 与同步 ping 的时间差绝对值 ≤0.2 秒。逐项披露缺失与无法核实标注 ping 尺度的排除数。候选为该帧所有有效相机鱼框，包括只有相机标注的干扰框。正确要求候选与查询来自该帧同一标注记录。若最近距离严格并列，沿用原实现依原始顺序取首个，登记并列情况。
3. 相机使用 1725×974 裁剪图上 xywh 框中心分别除以宽、高。声呐使用作者 `polar_to_fan` 默认高度 512、标注 ping 对应模式的标定波束与最大量程。依 `fan_width` 与 `fan_xy` 将角距矩形外缘的全部 x/y 极值投到扇形，取轴对齐包围框中心，分别除以扇形宽、高。越过传感器支持范围的框单列，不外推。冻结 `../stage3-geometry.json` 中的仿射矩阵与欧氏半径 0.19865965115312767，最近候选距离 ≤ 半径即关联。与原实现一样，每个声呐框独立选择，允许多对一，不重新拟合或调半径。
4. 两种时间口径分别报查询数 Q、来源帧/轨迹数、已关联 L、关联到对应鱼 C、错联 L−C、拒绝 Q−L，链接率 L/Q、有条件正确率 C/L、全查询正确率 C/Q，分帧内一个和至少两个有效相机框。单框只能检验位置是否落入半径。另报到正确框的中心距离中位数和第90百分位、同步质量及两种时间差，区分距离过远与误选同帧其他鱼。所有分母为零的比例记为不可估计。
5. 同一录音和重复出现的鱼不能提供多个独立录音；各值均为描述性观测。鱼标注不构成完整背景与所有物体普查，不据此计算检测召回、误报或推断十类纠错。未看到多条有竞争候选的鱼时，仅可报告对应框实际落在半径内的比例。

来源为 [SOVIS 数据说明](https://huggingface.co/datasets/weitung1121/SOVIS/blob/559ca7cd4ec2e073f415bd45b458ea7d11d23be1/README.md)、[作者几何实现](https://huggingface.co/datasets/weitung1121/SOVIS/blob/559ca7cd4ec2e073f415bd45b458ea7d11d23be1/tools/sovis.py)、[波束角度表](https://huggingface.co/datasets/weitung1121/SOVIS/blob/559ca7cd4ec2e073f415bd45b458ea7d11d23be1/calibration/sonar_bearings.csv) 和 [fish/train](https://huggingface.co/datasets/weitung1121/SOVIS/blob/559ca7cd4ec2e073f415bd45b458ea7d11d23be1/data/fish/train.parquet)。
