# RGBS2K 双臂独立评估

程序只读取显式传入的声呐 COCO 真值、帧清单与各模型的检测候选。可在没有 GPU 或训练仓库的机器上运行。依赖 Python 3.9+、NumPy、SciPy 和 pycocotools。先用 `python check_evaluator.py -v` 检查匹配、NMS、COCO AP 和缺相机回退。

从本实验目录对单种子运行：

```sh
python eval/evaluate.py --gt data/sonar-val.json --frames data/freeze.json \
  --seed 0 --baseline seed0/a.json --fusion seed0/b.json --no-rgb seed0/b_no_rgb.json \
  --shuffled seed0/b-shuf.json --out seed0/scores.json
```

三种子使用同一条命令，依次追加每个 seed 的 `--seed`、`--baseline`、`--fusion`、`--no-rgb`。如比较错配，再为每个种子追加 `--shuffled`。各列表按相同的种子顺序传入，每个清单可用 `seed` 声明其实际运行种子。结果文件原子写入。百分制展示时，将 AP、召回率、净纠错率及 AP 差乘 100。

## 输入约定

- `--gt` 使用同一套声呐原图像素坐标、正面积 bbox 和固定类别 ID，标注明确到实例。歧义标注和拥挤区域需先按协议处理。工具拒收 `iscrowd`、`ignore` 和无效框。帧可无标注、无预测或仅在声呐端可见。
- `--frames data/freeze.json` 会验证本实验 `sonar-val.json` 的 SHA-256 和成员，从图像元数据取样本 ID 与双端共享至少两类的标志。此版本缺真实录音，不计算录音区间。也可传独立 JSON，`rows` 为每帧一行，字段是 `image_id`、`sample_id`、`complex_shared_multiclass`（布尔）、`recording_id`（字符串或 null）。有记录支持独立训练/评估划分时才设置顶层 `recording_splits_verified: true`。可在 `shuffle_description` 填写额外对照的置换来源。
- 使用相同 `category_ids` 顺序导出每格的连续 box 和分类概率。原始 COCO 类别 ID 可以不从 0 开始。每一帧都要出现，图像 ID 与声呐 GT 完全一致。不要先裁剪低分、分模态筛选帧或按 GT 选择候选。

推荐逐帧压缩的 NPZ。JSON 示例中的 ID 为接口示意。

```json
{
  "format": "raw-yolox-npz-v1",
  "seed": 0,
  "npz_file": "a.npz",
  "category_ids": [1, 2, 3],
  "frames": [{"image_id": 747}]
}
```

NPZ 内每帧一个数组，键为十进制 `image_id`，如 `np.load(path)["747"]`。按原始格点 ID 固定行序，形状为 `N × (5+C)`，列依次为原图像素 `x,y,w,h`、objectness 概率、各类 sigmoid 概率。允许 float32/64；有效原始输出应覆盖所有格点。没有候选的帧显式给零行。评分时每次只载入一帧，无需将整个 ZIP 解压到磁盘。

无 RGB 对照需从 B 实际关闭相机后导出。比较同一图中各格点的坐标、objectness 和全部类别分数；带 RGB 的 B 与错配臂也须逐格保持 A 的框与 objectness。若无 RGB 清单复用同一 A 的 NPZ，清单必须含 `independent_no_rgb_sha256_by_image_id`，其键覆盖全部图像 ID，其值从实际无 RGB 前向的原图候选矩阵独立计算 `sha256(np.ascontiguousarray(matrix).tobytes())`。显式相等检查失败时终止。

支持小规模 `raw-yolox-v1` JSON：同样的 `category_ids`、`frames`，每个帧条目加 `candidates`，每行含 `candidate_id`、`bbox`、`objectness` 和 `class_scores`。历史保存的 COCO 后处理结果需封装成 `postprocessed-coco-v1`，每帧候选改用 `candidate_id`、`bbox`、`category_id`、`score`，同时列出空帧。此模式对现存候选复算 AP，以保存框诊断共同定位。无法逆转旧阈值/NMS，因此报告标记为历史诊断，缺 RGB 核验仅能检查保存的检测结果。各臂及种子不能混用原始与旧后处理证据。

## 指标

- **总体 AP50**。每格取最高类别概率，与 objectness 相乘，保留 score≥0.01，按类别做 NMS（IoU 0.65）。按 COCO 的 maxDets=100 对每图每类计分，使用 101 个召回采样点。MMDetection 3.3 的 YOLOX 预测函数在格点取单类别最高分时直接按 score 筛选，没有按配置中的 `nms_pre` 预截 1,000 格。每个种子的全量点估计均同官方 pycocotools 逐类精确度校核。无 GT 的类别输出 null，全无 GT 的子集 AP 同样为 null。
- **固定操作点**。统一 score≥0.25，类别无关 NMS IoU 0.65，每图最多 100 框。按分数降序、原始候选 ID 升序处理 NMS 平局。在 IoU≥0.50 的边上逐图求一对一指派，最大化命中数，再最大化总 IoU。先按 GT ID 与候选 ID 固定排序，再由 SciPy 的确定性指派求解平局。预测类别只在匹配完成后比较。
- **类别转移与全体目标**。同时报告两臂共同定位时的双对、错→对、对→错、双错，及仅 A 定位、仅 B 定位和均漏。净纠错率为 (错→对−对→错)/共同定位数。还报告定位召回、正确类召回、未匹配预测（含重复框）、含错类的误报、每帧未匹配数及空帧的报警比例和误报数。分母为零时输出 null。未匹配率不等于缺失 GT 的比例。错配对照另外给出真配对相对于错配对的直接差。均在全体与按掩码冻结的复杂子组计算，输出逐 GT 的匹配候选 ID、类别、IoU 和分数供复查。
- **录音区间**。仅当输入是原始格点、具有已核实录音划分、至少两个录音、正式三种子 0/1/2 齐全时，按录音配对有放回重采样 2,000 次（随机种子 20261210）。每抽保留各臂同一录音的所有帧与三种子配对，先算逐种子后等权平均。在该子组观测到的类别有任何一类在抽样中无 GT，则该次 AP 差不可估。若任一种子无共同定位目标，则该次净纠错率不可估。分别给出有效抽样数与百分位 95% 区间。录音少时，解释须注明实际录音数。无真实来源映射或只有编号块，不生成录音区间。
