# 民用海洋垃圾 · C²KD 合成数据联调

[独立设计](../../../experiment/plans/c2kd-marine-debris.md) · [CPU 复跑结果](../../../experiment/archive/marine-debris-c2kd-smoke/smoke.json)

已实现 A0、M1、M3 的 YOLOX-S 训练循环、断点恢复、声呐导出与原图 COCOeval。独立 [UXO 入口](uxo.py) 接入指定的声呐分档录音划分并启动本机 WSL 正式队列。启动、恢复、配方和产物见 [UXO 正式运行](../../../runs/uxo-c2kd-sonar-regime/README.md)。以下为原合成联调和通用接口。

## 从合成训练到独立评测

[训练与重载](train.py) · [原图 COCOeval](evaluation.py) · [合成流程](demo.py) · [已保存的三组结果](../../../ARTIFACTS.md#workflow-local-artifacts)

从工作流根目录执行以下 PowerShell。demo 自行生成一套独立的模拟清单和图片，输出目录必须是新路径。需要 pycocotools，本次为 2.0.11。

```powershell
Push-Location tools/baselines
try {
    $py = '/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python'
    $out = '../../runs/archive/litter-sim-' + (Get-Date -Format yyyyMMdd-HHmmss)
    wsl.exe -d Ubuntu-22.04 -- env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 $py -B -m unittest -v marine_debris_c2kd.test_contract marine_debris_c2kd.test_evaluation
    if ($LASTEXITCODE -ne 0) { throw "测试失败" }
    wsl.exe -d Ubuntu-22.04 -- env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 $py -B -m marine_debris_c2kd.demo --out $out
    if ($LASTEXITCODE -ne 0) { throw "闭环检查失败" }
    wsl.exe -d Ubuntu-22.04 -- env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 $py -B -m marine_debris_c2kd.train evaluate --weights "$out/M3/sonar.pt" --val "$out/simulated/val.jsonl" --batch 4 --out "$out/M3/standalone"
    if ($LASTEXITCODE -ne 0) { throw "独立验证失败" }
} finally {
    Pop-Location
}
```

### 训练接口

- `python -m marine_debris_c2kd.train fit --help` 查看选项。显式传入 --arm、--classes（空格分隔，固定顺序）、--train、--val 和 --out。可选 --initial 为本模块声呐初值。--device 默认 cpu。M1、M3 要求 --optical 为独立预训练光学检测器，A0 不加载光学分支。模拟入口另用固定随机教师。
- 光学权重须为同架构、类别和输入约定的 LitterDetector，可用 `export_detector(net, path, {"role":"optical","synthetic":False})` 打包已训练的光学端。声呐推理文件不可当作光学教师。模拟权重带标记，不作为实际训练初值。未包含外部光学模型的格式转换。
- 逐轮 SGD，5% 步数预热后余弦衰减、梯度范数上限 35。学生训练中 M1 教师冻结，M3 依进度联合更新。每个 epoch 最后原子替换 last.pt。未完成时以相同参数加 --resume 可从最近完整轮继续，核验配置、图像、清单和初值，恢复模型、优化器、随机状态。已完成的输出不会覆盖。
- 每组 config.json、history.json、last.pt、sonar.pt、summary.json 分别记录签名、各轮损失与覆盖、完整状态、单端推理权重和读数。末轮权重重载后生成 evaluation 下的 coco_gt.json、predictions.json 和 metrics.json。验证时只读声呐图像，以原图坐标汇总 COCO bbox AP，空帧保留，无对应标注的类别或面积桶为 null。score0 仅为合成检查的非空解码对照。

## 在本机复跑

从工作流根目录打开 PowerShell。已验证 WSL Ubuntu-22.04、Python 3.10、torch 2.7.1、MMDetection 3.3.0、MMCV 2.1.0，另依赖 MMEngine、NumPy 与 Pillow。仅借用现有 Python 环境。

```powershell
Push-Location tools/baselines
try {
    $python = '/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python'
    wsl.exe -d Ubuntu-22.04 -- env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 $python -B -m unittest -v marine_debris_c2kd.test_contract
    if ($LASTEXITCODE -ne 0) { throw "单元测试失败" }
    wsl.exe -d Ubuntu-22.04 -- env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 $python -B -m marine_debris_c2kd.smoke
    if ($LASTEXITCODE -ne 0) { throw "合成数据联调失败" }
} finally {
    Pop-Location
}
```

[smoke.py](smoke.py) 在系统临时目录写入 6 条模拟记录及其 PNG，然后走和真实清单相同的数据接口，退出自动清理。四类名称仅用于检查索引。六帧含缺光学、仅有单端身份、空帧及反序标注。随机初值、128×128、batch 6、固定学生学习率 0.0001、梯度裁剪 35。三步依次模拟 0%、20%、60% 进度，不对应真实训练轮次。标准输出为 JSON，第三方库的兼容性警告在标准错误流。

## 预留的数据接口

[data.py](data.py) 的 LitterPairs 接收一个按录音预划分的 UTF-8 JSONL，路径相对清单所在目录解析。每行一条记录，例如

```json
{"sample_id":"trip01-0001","recording":"trip01","sonar":{"image":"sonar/1.png","objects":[{"category":"bottle","pair_id":"b1","xyxy":[12,20,45,80]}]},"optical":{"image":"optical/1.png","objects":[{"category":"bottle","pair_id":"b1","xyxy":[28,30,66,90]}]}}
```

- 每端框用本端原始像素 [x1,y1,x2,y2]，上界为宽高。类别表按固定顺序传入，内部从 0 编号。输入转换成 RGB 浮点 [0,1]，等比缩放，右下补边。预测坐标仍在输入画布，后续真实评测需要映射回原图。
- pair_id 是同一条 sample 内已确认的同一件物品。单端或不确定身份可省略或填 null，保留检测监督。整端不可用时 optical 填 null 或省略。objects 必填，仅在确认为空时写 []。拒绝重复 ID、配对类别冲突和非法框。采集组互斥与身份真实性由清单制作者核验。
- 自定义数据源可以直接返回 Sample 和 View，沿用 collate。A0 设置 sonar_only=True，完全跳过光学图像和标注的加载。

```python
from marine_debris_c2kd.data import LitterPairs, collate
from torch.utils.data import DataLoader

def make_loader(manifest, classes, arm):
    data = LitterPairs(manifest, classes, size=640, sonar_only=(arm == "A0"))
    return DataLoader(data, batch_size=16, collate_fn=collate)
```

## 实现约定

[model.py](model.py) 使用原生 CSPDarknet、YOLOXPAFPN、YOLOXHead、SimOTA。IndexedSampler 只记录本次分配索引。每个实例的正样本分类 logits 求均值，按批内帧序和 pair_id 取交集，绝不按标注顺序匹配。

- A0 只构建声呐检测器。M1 固定独立光学检测器及其 BN，按全类别计算单向 KL。M3 至少三类，完整向量 Kendall τ>0 才保留，真类先严格删除，非目标类别的双向 KL 取均值。两种蒸馏均按整批声呐标注实例数归一，T=1。
- objective 接收 arm、student、teacher、batch、进度分数，返回总损失、未加权 KD 和统计。KD 权重在进度 10%–30% 从 0 到 0.25，M3 自 10% 起更新教师。make_optimizer 仅在 M3 传 teacher，起始即纳入优化器。schedule_lr 单独提供 5% 预热和余弦退火，已做边界测试，三步模拟固定学习率。
- [test_contract.py](test_contract.py) 与 [test_evaluation.py](test_evaluation.py) 共 14 项测试。未运行真实数据、外部教师或多种子实验。

## 2026-12-14 验证

三组初始状态及第一步更新后哈希相同。M1 两次均 10/10 对，教师含 BN 状态哈希不变。M3 两次 3/10、1/10 对通过，单独对 KD 求导，两端分类头梯度非零。默认阈值 0.01 下随机模型未出框。另用首帧阈值 0 触发非空 NMS，初次上限断言失败，核对发现本版本 YOLOXHead 的后处理未应用 max_per_img。已在 predict 显式按分数降序取前 100，复测三组均通过。该检查只验证接口。
