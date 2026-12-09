"""Read verified experiment summaries for the dashboard."""
from pathlib import Path
from statistics import mean, median

from monitor import read_json


ARCHIVE = Path('experiment/archive')
ALIGNMENT = ARCHIVE / 'cmold-2077-paper-alignment'
SINGLE_LOSS = ARCHIVE / 'cmold-single-loss'
GAP = ARCHIVE / 'cmold-reproduction-gap'
PSEUDO = ARCHIVE / 'sonar-human-pseudo-kd'
TRAIN2655 = Path('runs/sonar-teacher-cmold-2655')
FOLLOWUP = TRAIN2655 / 'ap50-followup'

AP = ('mAP', 'AP50', 'AP75')
AP_EXTENDED = (*AP, 'AP90')
PAIR_COLUMNS = ['组别', 'A mAP', 'C mAP', 'C−A mAP',
                'A AP50', 'C AP50', 'Δ AP50', 'A AP75', 'C AP75', 'Δ AP75']
COMMON_AC = (
    '沿用 YOLOX-S 学生、640×640 等比缩放补边、batch 8、训练期声呐横向镜像和 SGD 余弦学习率 '
    '0.00125 → 0.0000625，动量 0.9，权重衰减 0.0005。C 的师生候选各按 objectness 降序取同排名，'
    '阈值 0.10，温度 2，仅蒸馏 objectness 和分类，两项各 0.5，总权重 1。'
    '末轮用 actual raw 评分，score 0.01、NMS 0.65、maxDets 100。'
)
ALIGNMENT_SETTINGS = (
    ['设置', '旧 Train2091 原生 A/C', 'Train2077 · 5090 polar2 A/C', 'Train2077 · 本机 raw A/C'],
    [
        ['训练成员与框', '2,091 张，直接用已有声呐框。',
         '同一批录音里的 2,077 张，86 张 Core86 核心框＋1,991 张检测器伪框，映射到扇形。',
         '与 polar2 同一批 2,077 张和类别，使用原生矩形框。'],
        ['学生起点', 'COCO-S backbone/neck，从三类声呐检测起训。',
         'Core86 先训 50 轮，合并集微调 50 轮。正式 A/C 共用微调末轮 raw。',
         '共用同一份微调末轮 raw。'],
        ['相机教师', 'camera-only YOLOX-M，50 轮，蒸馏时冻结。',
         'camera-only YOLOX-S，200 轮，蒸馏时冻结。', '与 polar2 共用同一冻结教师。'],
        ['声呐与评测框', '原生矩形图，Val725 原生坐标框。',
         '官方 polar2 扇形图，同一 Val725，映射同帧框后取扇形坐标下的矩形包络。',
         '原生矩形图，Val725 原生坐标框。'],
        ['硬损失', 'objectness 按正样本数归一化，分类目标用 IoU 加权，框损失为 5 × (1−IoU²)。',
         'objectness 按全部格点归一化，分类目标用 one-hot，框损失为 1−IoU。',
         '沿用 polar2 的硬损失。'],
        ['训练量与设备', 'RTX 5090 D v2，seed 0–4，各 200 轮、52,400 步。',
         'RTX 5090 D v2，seed 0，各 200 轮、52,000 步。',
         'RTX 5060 Ti，seed 0–4，各 200 轮、52,000 步。'],
    ],
    COMMON_AC,
)


def score_cells(scores, keys=AP):
    return [scores.get(key) for key in keys]


def pp(value):
    return f'{value:+.2f} 点' if value is not None else None


def paired_row(label, a, c):
    row = [label]
    for key in AP:
        left, right = a.get(key), c.get(key)
        row += [left, right, pp((right - left) * 100) if left is not None and right is not None else None]
    return row


def result_block(title, columns, rows, note, settings=None):
    block = dict(title=title, columns=columns, rows=rows, note=note)
    if settings:
        names, differences, common = settings
        block['settings'] = dict(columns=names, rows=differences, note=common)
    return block


def alignment_blocks(root, local):
    polar = read_json(root / ALIGNMENT / 'polar2-seed0-5090/results.json', {}) or {}
    native = read_json(root / SINGLE_LOSS / 'native-seeds-234/results.json', {}) or {}
    pairs = sorted(local.get('pairs', []), key=lambda pair: pair['seed'])
    polar_scores = {key: item['scores'] for key, item in polar.get('endpoints', {}).items()}
    if {'a-0', 'c-0'}.issubset(polar_scores):
        rows = [paired_row('5090 polar2 · seed 0', polar_scores['a-0'], polar_scores['c-0'])]
        rows += [paired_row('本机 raw · seed 0', pair['a'], pair['c'])
                 for pair in pairs if pair['seed'] == 0]
        rows += [paired_row('旧 Train2091 原生 · seed 0', pair['a'], pair['c'])
                 for pair in native.get('pairs', []) if pair['seed'] == 0]
        yield result_block('Train2077 / Train2091 · raw 与 polar2 的设置和结果', PAIR_COLUMNS, rows,
                           '每行是同 seed 的末轮 A/C。极坐标框与原生框使用各自的坐标口径，本机 raw 和 5090 polar2 同时存在设备差异。',
                           ALIGNMENT_SETTINGS)

    if pairs:
        deltas = [pair['delta_pp']['mAP'] for pair in pairs]
        note = (f'已验收 {len(pairs)}/5 对，{sum(x > 0 for x in deltas)}/{len(deltas)} 对为正，'
                f'均值 {pp(mean(deltas))}，中位数 {pp(median(deltas))}。')
        if len(deltas) == 5:
            trimmed = mean(sorted(deltas)[:-1])
            note += (f'范围 {pp(min(deltas))} 至 {pp(max(deltas))}，删去最高增益后均值 {pp(trimmed)}。'
                     + ('达到预登记判据。' if sum(x > 0 for x in deltas) >= 4 and mean(deltas) > 0 and trimmed > 0
                        else '未达到预登记判据。'))
        yield result_block('Train2077 · 本机原生矩形五种子 · Val725', PAIR_COLUMNS,
                           [paired_row(f"seed {pair['seed']}", pair['a'], pair['c']) for pair in pairs],
                           note, (['设置', 'A 纯声呐', 'C CMOLD'], [
                               ['惟一改动', '三类声呐硬监督。', '在相同硬监督上叠加冻结相机教师的 objectness 和分类蒸馏。'],
                               ['共同起点与日程', 'Core86 → 2,077 张合并集微调末轮，200 轮 / 52,000 步。', '沿用 A 的同 seed 起点、样本与镜像顺序。'],
                               ['验收', 'Val725 原生框，逐臂复算 pooled COCOeval。', '每对均验收后计入；优先 C 须 ≥4/5 为正，均值及删去最高增益后的均值均为正。'],
                           ], COMMON_AC))

    endpoints = local.get('endpoints', {})
    finetune = endpoints.get('finetune', {})
    phases = [('Core86 原权重', finetune.get('before', {})), ('合并集微调末轮', finetune),
              ('相机教师末轮 · 相机框', endpoints.get('camera', {}))]
    rows = [[label, *score_cells(phase['scores'])] for label, phase in phases if 'scores' in phase]
    if rows:
        yield result_block('Train2077 · Core86、合并集微调与相机教师', ['阶段', *AP], rows,
                           '声呐前后两行使用同一 Val725 原框；相机行使用独立的相机坐标框。',
                           (['设置', 'Core86 → 合并集声呐微调', 'camera-only teacher'], [
                               ['训练成员与标注', '86 张核心先训；再用 86 张核心框＋1,991 张伪框微调。',
                                '同一批配对的相机帧，使用相机标注。'],
                               ['起点与硬损失', '加载 Core86 第 50 轮 actual raw；使用原生 YOLOX 硬损失。',
                                'COCO-S backbone/neck 和新三类头；使用原生 YOLOX 硬损失。'],
                               ['训练量与设备', '合并集在 5090 完成 50 轮、13,000 步。',
                                '本机 5060 Ti 完成 200 轮；末轮权重在学生训练时冻结。'],
                           ], '两阶段均用独立 SGD 日程、无镜像。微调末轮成为正式 A/C 的共享起点。'))
    if native.get('pairs'):
        summary = native['all_five']
        yield result_block('Train2091 · 旧标签原生五种子 · Val725', PAIR_COLUMNS,
                           [paired_row(f"seed {pair['seed']}", pair['a'], pair['c'])
                            for pair in sorted(native['pairs'], key=lambda pair: pair['seed'])],
                           f'五对 mAP 均值 {pp(summary["mean"])}，中位数 {pp(summary["median"])}，'
                           f'{summary["positive"]}/5 对为正，删去最高增益后均值 {pp(summary["mean_without_largest"])}。',
                           (['设置', 'A 原生', 'C 原生＋CMOLD'], [
                               ['成员与坐标', 'Train2091 已有标签 / Val725 原生框。', '与 A 共用声呐成员和原框，另外读取配对相机帧。'],
                               ['教师和初始化', 'COCO-S backbone/neck；三类头。', '相同学生起点＋冻结 camera-only YOLOX-M 第 50 轮 actual raw。'],
                               ['硬损失和预算', '按正样本数归一化，分类 IoU 加权，5 × (1−IoU²)。', '同硬损失，惟一增项为 CMOLD。各 200 轮、52,400 步。'],
                           ], COMMON_AC))

    candidate = read_json(root / ALIGNMENT / 'polar2-seed0-5090/candidate-audit/results.json', {}) or {}
    rows = []
    for arm, values in candidate.get('arms', {}).items():
        for key, label in [('actual', '实际评分'), ('rerank_only', '只理想排序'),
                           ('same_class', '同类候选上界'), ('any_class', '任意类候选上界')]:
            scores = values.get('scores', {}).get(key, {}).get('metrics', {})
            if scores:
                rows.append([arm.upper(), label, *score_cells(scores)])
    if rows:
        coverage = candidate['arms']['c-0']['coverage']['75']
        yield result_block('5090 polar2 · 候选框能达到的定位上界', ['组别', '评分操作', *AP], rows,
                           f'Val725 中 C 有 {coverage["no_candidate"]} 张在 IoU .75 缺少任意类别的过线框。',
                           (['设置', '实际模型', '候选诊断'], [
                               ['输入与权重', '各自 epoch 200 actual raw，完整 Val725 polar2。', '固定两组已经生成的末轮候选。'],
                               ['定位与类别', '使用模型原始框、类别和置信度。', '依次检查只改排序、按真类选已有框、允许从其他类择框并改类。'],
                           ], '理想操作使用真值，只用于估算现有候选能够达到的上界。'))


def loss_blocks(root):
    factorial = read_json(root / SINGLE_LOSS / 'factorial/results.json', {}) or {}
    rows = []
    specs = [('native', '原生'), ('eq21', '仅式 (21)'), ('eq23', '仅式 (23)'), ('eq21_23', '式 (21)+(23)')]
    for seed in range(2):
        for arm, label in specs:
            name = f'seed {seed} · {label}'
            pair = [factorial.get('arms', {}).get(f'{arm}-{method}-{seed}', {})
                    .get('scores', {}).get('200', {}).get('pooled', {}) for method in ('a', 'c')]
            if any(pair):
                completed = '两臂已验收' if all(pair) else '另一臂末轮待验收'
                rows.append([*paired_row(name, *pair), completed])
    if rows:
        yield result_block('Train2091 · 硬损失式 (21)/(23) 分项对照', [*PAIR_COLUMNS, '状态'], rows,
                           f'严格确定性流程已验收 {factorial.get("accepted", 0)}/16 个端点。差值只在同设置 A/C 均有第 200 轮时计算。',
                           (['条件', 'objectness BCE 分母', '框损失'], [
                               ['原生', '正样本数，最小 1', '5 × (1−IoU²)'],
                               ['仅式 (21)', '全部格点数', '5 × (1−IoU²)'],
                               ['仅式 (23)', '正样本数，最小 1', '1−IoU'],
                               ['两式同时修改', '全部格点数', '1−IoU'],
                           ], '同卡 5090、同 seed 初始化与镜像次序、固定相机 M 教师。每臂 52,400 步。四种条件均保留分类 IoU 加权与 SimOTA。各自比较纯声呐 A 和完整 C。'))
    historical = read_json(root / GAP / 'training/full-results.json', {}) or {}
    rows = []
    for label, a, c in [('历史 50 轮', 'historical-a-0', 'historical-c-0'),
                        ('原生 200 轮', 'full-native-a-0', 'full-native-c-0'),
                        ('式 (21)+(23) 200 轮', 'full-eq21_23-a-0', 'full-eq21_23-c-0')]:
        scores = []
        for key in (a, c):
            arm = historical.get('arms', {}).get(key, {})
            scores.append(arm.get('evaluations', {}).get(str(arm.get('epochs', 50)), {}).get('pooled', {}))
        if all(scores):
            rows.append(paired_row(label, *scores))
    if rows:
        yield result_block('Train2091 · 早期同步训练与纸面双改', PAIR_COLUMNS, rows,
                           '完整 Val725 原框，第 50 轮历史端点与两套第 200 轮端点分列。',
                           (['设置', '200 轮原生', '200 轮纸面双改'], [
                               ['objectness / 框', '正格分母 / 5 × (1−IoU²)。', '全格点分母 / 1−IoU。'],
                               ['分类与蒸馏', 'IoU 目标，固定相机 M；同条件比较 A/C。', '沿用分类目标和教师；C 加两项响应蒸馏。'],
                           ], '200 轮对照固定 seed 0、同卡、配对顺序和学生初始化；早期流程与后续严格确定性分项结果分别报告。'))
    representation = read_json(root / GAP / 'representation/training-results.json', {}) or {}
    rows = []
    for seed in range(2):
        for mode, label in [('raw', '原生矩形'), ('fan', 'polar2')]:
            pair = [representation.get('arms', {}).get(f'{mode}-{method}-{seed}', {}).get('pooled', {})
                    for method in ('a', 'c')]
            if all(pair):
                rows.append(paired_row(f'{label} · seed {seed}', *pair))
    if rows:
        yield result_block('Train384 · 原生矩形与 polar2 小样本对照 · Val445', PAIR_COLUMNS, rows,
                           '只在相同表示和 seed 内计算 C−A；两种表示对应不同坐标口径的参考框。',
                           (['设置', 'raw', 'polar2'], [
                               ['图像与框', '原始矩形图和冻结的回波框。', '同一批帧按官方 polar2 成图，框用其映射包络。'],
                               ['训练与验证', '三类各 128 对训练，固定四条录音的 Val445。', '同一清单、同 ID；评分使用扇形框。'],
                           ], '5060 Ti、seed 0/1、50 轮 / 2,400 步、batch 8、无镜像。同 seed 固定 YOLOX-S 初始化与既有 Train4787 的相机 M 教师。'))


def pseudo_blocks(root):
    full = (read_json(root / PSEUDO / 'full-dev-725/scores.json', {}) or {}).get('scores', {})
    corrected = (read_json(root / PSEUDO / 'label-components/corrected-c-scores.json', {}) or {}).get('scores', {})
    rows = []
    for ref, label in [('old', '原始框'), ('v1', '连续主体回波框')]:
        scores = full.get(ref, {}).get('full', {})
        for seed in range(2):
            for arm, train in [('existing', '已有框'), ('mixed', '核心＋伪标签')]:
                pair = [scores.get(f'{arm}-{group}-{seed}', {}) for group in ('a', 'c')]
                if all(pair):
                    rows.append(paired_row(f'{label} · {train} · seed {seed}', *pair))
            pair = [corrected.get(f'{group}-{seed}', {}).get(ref, {}) for group in ('pseudo-box-a', 'corrected-c')]
            if all(pair):
                rows.append(paired_row(f'{label} · 改 8 张伪类别 · seed {seed}', *pair))
    if rows:
        yield result_block('Train382 · 核心与伪标签、类别修正 · Val725', PAIR_COLUMNS, rows,
                           '原始框与连续主体回波框使用同一批 725 张。各行在同一参考下比较 A/C。',
                           (['设置', '已有框', '核心＋伪标签', '修改 8 张伪类别'], [
                               ['成员', '固定同一批 382 对的训练成员。', '96 张核心框＋286 张筛选后的检测器伪标签。', '仍是同一批 382 对。'],
                               ['类别与框', '保留已有声呐训练类别和坐标。', '余下训练帧的类别与坐标来自初始检测器。', '8 张由类 3 改为类 2，坐标逐张沿用；对应 A 是伪框＋既有类。'],
                               ['评测参考', '已有 Val725 框。', '同一 725 张另用连续主体回波参考框复评。', '同时报告两套参考。'],
                           ], '本机 5060 Ti，seed 0/1、2,400 步；同 seed 固定初始化、顺序和相机教师。各 C 启用完整 CMOLD。'))

    components = (read_json(root / PSEUDO / 'label-components/scores.json', {}) or {}).get('scores', {})
    rows = []
    for ref, label in [('old', '原始框'), ('v1', '连续主体回波框')]:
        for seed in range(2):
            for arm, train in [('existing', '已有类＋已有框'), ('pseudo-class', '伪类＋已有框'),
                               ('pseudo-box', '已有类＋伪框'), ('mixed', '伪类＋伪框')]:
                scores = components.get(f'{arm}-a-{seed}', {}).get(ref, {})
                if scores:
                    rows.append([label, f'seed {seed}', train, *score_cells(scores, AP_EXTENDED)])
    if rows:
        yield result_block('Train382 · 伪标签的类别 × 框坐标消融', ['Val725 参考', '种子', '纯声呐训练标签', *AP_EXTENDED], rows,
                           '四种纯声呐 A 分别在旧框、连续主体回波框上回评。',
                           (['因素', '基准', '替换'], [
                               ['非核心 286 张的类别', '训练数据已有类别。', '检测器预测类别。'],
                               ['非核心 286 张的坐标', '训练数据已有框。', '检测器预测框。'],
                           ], '四格交叉固定 382 对成员、核心 96 张、模型与训练日程。两个种子的类别与坐标效应分开看。'))

    continuous = (read_json(root / PSEUDO / 'continuous-echo-53/scores.json', {}) or {}).get('scores', {})
    style = (read_json(root / PSEUDO / 'ai-styles/scores.json', {}) or {}).get('scores', {})
    repeat = (read_json(root / PSEUDO / 'ai-styles/repeat-blind/scores.json', {}) or {}).get('scores', {})
    native = (read_json(root / PSEUDO / 'ai-styles/repeat-blind/train2091-existing-seeds.json', {}) or {}).get('scores', {})
    for title, saved, recipes, references, note, settings in [
        ('53 张开发帧 · 连续主体回波参考框', continuous, [('existing', 'Train382 已有框'), ('mixed', 'Train382 混合标签'), ('viewer', '历史 Train2655')],
         [('old', '旧框'), ('v1', '连续主体回波框')], '同一批可画的 53 张，各模型使用已有末轮预测。',
         (['设置', '旧框', '连续主体回波框'], [['参考', '保留既有开发标注。', '复核可见的连续主体回波，48 张有框修订。']],
          '冻结预测和成员，训练成员不同的历史 Train2655 单列。')),
        ('53 张开发帧 · AI 紧框与可见范围框', style, [('existing', 'Train382 已有框'), ('mixed', 'Train382 混合标签'), ('viewer', '历史 Train2655')],
         [('original', '旧框'), ('R1', 'R1 紧框'), ('R2', 'R2 可见范围框')], '同一批可画的 53 张，固定 A/C 预测作边界风格敏感性复评。',
         (['设置', 'R1 紧框', 'R2 可见范围框'], [['标注规则', '按紧贴主体回波画框。', '覆盖可辨的可见范围。']],
          '每种规则由一位独立 AI 标注者实施。')),
        ('53 张开发帧 · 第二轮独立复标', repeat, [('existing', 'Train382 已有框'), ('mixed', 'Train382 混合标签')],
         [('original', '旧框'), ('R1', 'R1'), ('R2', 'R2')], '两位新 AI 标注者分别完成同一盲包，共同可画 53 张。',
         (['设置', '数据', '回评'], [['输入', '同一批 54 张声呐开发图，保留共同可画集。', '冻结训练与预测，分别用两套参考框评估。']],
          '每套参考只用于开发敏感性分析。')),
        ('Train2091 · 独立复标与完整 Val725 回评', native, [('native', 'Train2091 原生')],
         [('original725', '原框 725 张'), ('original53', '原框 53 张'), ('R1', 'R1 53 张'), ('R2', 'R2 53 张')],
         '同一组纯声呐 A/C 权重，以四套参考回评。',
         (['设置', '完整原框', '53 张开发子集'], [['成员与参考', '冻结 Val725 原框。', '固定同一批 53 张，分别用旧框和两套 AI 复标。']],
          '同一 Train2091 原生 seed 0/1 末轮预测；汇报每套评测下的配对差。')),
    ]:
        rows = []
        for ref, ref_label in references:
            for arm, train_label in recipes:
                for seed in range(2):
                    pair = [saved.get(f'{arm}-{group}-{seed}', {}).get(ref, {}) for group in ('a', 'c')]
                    if all(pair):
                        rows.append(paired_row(f'{ref_label} · {train_label} · seed {seed}', *pair))
        if rows:
            yield result_block(title, PAIR_COLUMNS, rows, note, settings)


def diagnostic_blocks(root):
    pseudo_review = read_json(root / PSEUDO / 'train2091-core86/random-review/comparison.json', {}) or {}
    states = pseudo_review.get('states', {})
    if states:
        yield result_block('Train2091 · Core86 伪标签筛选与 2,077 张发布版',
                           ['处理状态', '张数'], [
                               ['纳入的检测器伪标签', states.get('accepted')],
                               ['低于置信门槛', states.get('below_threshold')],
                               ['明显截框，隔离', states.get('visual_reject')],
                               ['边界不确定，隔离', states.get('previous_visual_uncertain')],
                               ['原已有类别冲突，发布版保留模型预测', len(pseudo_review.get('original_conflicts', []))],
                               ['加上 Core86 后的正式训练成员', pseudo_review.get('combined')],
                           ], '类别冲突计数与纳入计数重叠；原始推理覆盖 2,005 张非核心训练帧。',
                           (['设置', '较早的发布', '正式 2,077 张版本'], [
                               ['核心来源', 'Train2091 内 86 张 agent 辅助复核的声呐框。', '使用同一份 Core86。'],
                               ['类别冲突', '初版隔离 85 张与已有训练类冲突的预测。', '取消按已有类筛除；对过线候选重新随机抽检。'],
                               ['坐标质检', '隔离先前难判的帧。', '隔离一张明显截框并保留先前的难判隔离。'],
                           ], '初始声呐检测器先在 Core86 训练 50 轮，冻结预测后再做筛选与合并。'))

    candidate = read_json(root / GAP / 'training/viewer-candidate-gap.json', {}) or {}
    rows = []
    for seed, item in sorted(candidate.items()):
        for arm, group in sorted(item['arms'].items()):
            for key, label in [('actual', '实际评分'), ('rerank_only', '只理想排序'),
                               ('same_class', '同类候选上界'), ('any_class', '任意类候选上界')]:
                scores = group.get('scores', {}).get(key, {}).get('metrics', {})
                if scores:
                    rows.append([f'seed {seed}', arm.upper(), label, *score_cells(scores)])
    if rows:
        yield result_block('Train2655 · 固定候选的定位上界 · Val725', ['种子', '组别', '操作', *AP], rows,
                           '固定训练后的候选，报告实际结果与三种使用真值的上界；留一录音另有复算。',
                           (['设置', '实际端点', '上界诊断'], [
                               ['权重与输入', '两种子的镜像 A/C 第 50 轮输出，固定 Val725。', '沿用已经生成的所有候选。'],
                               ['唯一变化', '正常检测得分。', '先只改排序，再允许选同类或任意类已有框；任意类允许改类。'],
                           ], '用于分辨排序、类别与是否存在足够准确的框。'))

    rows = []
    for seed in range(2):
        saved = (read_json(root / SINGLE_LOSS /
                           f'native-localization/strict-seed-{seed}/cpu/seed-{seed}-results.json', {}) or {}).get('scores', {})
        rows += [[f'seed {seed}', code[0].upper(), code[1].upper(), code[2].upper(), *score_cells(scores)]
                 for code, scores in sorted(saved.items())]
    if rows:
        yield result_block('Train2091 · 固定网格交换几何和评分 · Val725', ['种子', '中心', '宽高', '评分响应', *AP], rows,
                           'A 和 C 指张量来源。每行组合后沿用统一解码和 COCOeval。',
                           (['设置', '原始 A/C', '跨模型交换'], [
                               ['权重与网格', '同 seed 的原生第 200 轮端点。', '同图、同网格位置，分别取中心、宽高和整组评分响应。'],
                               ['评价', '复现两个纯来源端点。', '冻结 Val725 原框，比较交换前后的量化变化。'],
                           ], '属于冻结权重的诊断，不增加训练样本或更新。'))

    step = read_json(root / SINGLE_LOSS / 'one-step/results.json', {}) or {}
    rows = []
    for start, item in sorted(step.get('starts', {}).items()):
        for batch, run in enumerate(item['batches'], start=1):
            measurements = [run['effects'][variant]['movement_vs_hard']['best_iou']
                            for variant in ('obj', 'cls', 'both')]
            rows.append([start.upper(), batch,
                         *[f'{effect["mean_signed_iou"] * 1_000_000:+.2f}' for effect in measurements],
                         f'{measurements[-1]["mean_center_px"]:.4f}', f'{measurements[-1]["mean_size_px"]:.4f}'])
    if rows:
        yield result_block('Train2091 · 一次 KD 更新后的框位移',
                           ['起点', '训练批次', '只加 objectness Δ IoU（百万分之一）',
                            '只加分类 Δ IoU（百万分之一）', '完整 KD Δ IoU（百万分之一）',
                            '完整 KD 中心位移（像素）', '完整 KD 宽高位移（像素）'], rows,
                           '每列相对仅用硬损失做一步更新。IoU 为固定网格在 72 张开发图上的平均变化。',
                           (['设置', '固定条件', '本次干预'], [
                               ['训练初态', '各自恢复旧 seed 0 第 50 轮权重、BN 和 SGD 动量。', '分别从长期纯声呐 A 和已经蒸馏的 C 起步。'],
                               ['训练批次', '各起点取三个不同的 8 图批次，每次恢复原状态。', '一步分别加零倍、仅 objectness、仅分类或完整 KD。'],
                               ['读数', '更新前为每张图固定 IoU 最高的网格。', '读更新后该格的框、IoU 与相对硬损失的位移。'],
                           ], '零倍 KD 逐位复现，所有裁剪系数均为 1。结论限于单步的共享特征影响。'))


def camera_blocks(root):
    camera = root / 'runs/camera-teacher-train2655-val885'
    fields = (*AP_EXTENDED, 'AP95')
    rows = []
    for epoch in range(10, 51, 10):
        node = camera / f'train/monitor_val_actual_raw_epoch{epoch:03}'
        values = (read_json(node / 'metrics.json', {}) or {}).get('pooled', {})
        if values:
            values = {**values, **(read_json(node / 'high-iou.json', {}) or {})}
            rows.append(['Val885', epoch, *score_cells(values, fields)])
    values = (read_json(camera / 'test885/result/metrics.json', {}) or {}).get('pooled', {})
    if values:
        rows.append(['Test885', 50, *score_cells(values, fields)])
    if rows:
        yield result_block('Train2655 · camera-only YOLOX-M · Val885 / Test885', ['划分', '轮次', *fields], rows,
                           '教师只读取相机图和相机标注。Test885 使用预先指定的末轮 actual raw。',
                           (['设置', '训练和 Val885', 'Test885'], [
                               ['成员', '2,655 张相机训练、885 张相机验证。', '另一份冻结 885 张测试清单。'],
                               ['模型与选点', 'COCO-M backbone/neck，YOLOX-M，seed 0；每 10 轮记录验证。', '固定 epoch 50 actual raw。'],
                           ], 'RTX 5090 D v2，640 等比补边、batch 8，50 轮 / 16,600 步。'))

    two = read_json(camera / 'camera-cross-class-replacement/comparisons.json', {}) or {}
    more = read_json(camera / 'camera-more-recording-replacements/comparisons.json', {}) or {}
    rows = []
    if two.get('original'):
        rows.append(['冻结 Test885 原构成', 885, *score_cells(two['original'], fields)])
    for remove_count in range(2, 6):
        variants = two.get('variants', []) if remove_count == 2 else more.get('variants', [])
        matches = [item['scores'] for item in variants if len(item['removed']) == remove_count and item['scores'].get('images') == 885]
        if matches:
            rows.append([f'事后替换 {remove_count} 条的最高分', 885,
                         *score_cells(max(matches, key=lambda score: score['mAP']), fields)])
    if len(rows) > 1:
        yield result_block('Train2655 相机教师 · 录音构成敏感性', ['构成', '图数', *fields], rows,
                           '各替换行按教师分数选出，用于诊断录音构成。',
                           (['设置', '冻结 Test885', '录音替换诊断'], [
                               ['权重', '相机 M 第 50 轮 actual raw。', '沿用相同权重和原相机评估器。'],
                               ['成员', '固定原测试清单。', '移除低分原录音，从候选相机录音补足 885 张。'],
                               ['口径', '正式 Test885 总体评分。', '每个替换数展示已保存 885 张构成中最高 mAP；类别与录音比例随之变化。'],
                           ], '替换组用于相机端构成分析，声呐配对仍需另行准入。'))


def train2655_blocks(root):
    scored = (read_json(root / TRAIN2655 / 'combinations/test885/verified.json', {}) or {}).get('results', {})
    rows = []
    for key, item in sorted(scored.items(), key=lambda entry: ('flip' in entry[0], entry[0])):
        seed, arm = key.split('/')
        mode = '镜像' if 'flip' in arm else '原图'
        baseline = scored.get(f'{seed}/a-flip' if mode == '镜像' else f'{seed}/a', {}).get('test', {})
        test = item.get('test', {})
        if test and baseline:
            rows.append([mode, seed, arm, *score_cells(test), pp((test['mAP'] - baseline['mAP']) * 100)])
    if rows:
        yield result_block('Train2655 · 组合冻结 Test885', ['训练方式', '种子', '组别', *AP, 'Δ mAP'], rows,
                           '固定 22 份第 50 轮 actual raw，统一在原声呐 Test885 评分。差值对应同 seed、同训练方式的 A。',
                           (['设置', '原图训练', '镜像训练'], [
                               ['比较基线', '同 seed 纯声呐 A。', '同 seed A＋声呐镜像。'],
                               ['变化项', '教师、KD 或相机多视图方案。', '固定声呐镜像，对照同组教师、KD 或相机多视图。'],
                               ['组合', 'B 同模态 KD、C 跨模态 CMOLD、F 融合教师。', '同样比较 B/C/F，按实验组启用相机多视图。'],
                           ], '同一 Test885 清单、50 轮 actual raw。Val885 在单独的组合表呈现。'))

    mechanisms = read_json(root / TRAIN2655 / 'kd-mechanisms/comparisons.json', {}) or {}
    rows = [[item['method'], item['reference'], f'seed {seed}',
             *(pp(scores[key] * 100) if scores.get(key) is not None else None for key in AP)]
            for item in mechanisms.get('comparisons', []) for seed, scores in sorted(item['seeds'].items())]
    if rows:
        yield result_block('Train2655 · C 分支与 F 教师机制 · Val885', ['方法', '同种子对照', '种子', 'Δ mAP', 'Δ AP50', 'Δ AP75'], rows,
                           '同 GPU、同 seed 的末轮配对差使用原图 Val885。',
                           (['设置', 'C 分支消融', 'F 教师对照'], [
                               ['变化项', '完整蒸馏、仅 objectness、仅分类。', '真配双端融合相机与容量相同的声呐单端校准、直接声呐 M 等对照。'],
                               ['检验问题', '哪一项响应提供得分或定位增益。', '收益能否用声呐排序或校准解释。'],
                           ], '同一 RTX 5090 D v2、声呐镜像，末轮 50 轮 / 16,600 步。'))

    holdout = read_json(root / TRAIN2655 / 'recording-holdout-110049/comparisons.json', {}) or {}
    rows = []
    for seed, item in sorted(holdout.get('seeds', {}).items()):
        for arm, group in sorted(item['groups'].items()):
            scores = group.get('holdout', {}).get('pooled', {})
            if scores:
                rows.append([f'seed {seed}', arm, *score_cells(scores, AP_EXTENDED)])
    if rows:
        yield result_block('Train2601 · 迫击炮 110049 录音留出', ['种子', '组别', *AP_EXTENDED], rows,
                           '54 张原声呐图，仅作开发录音留出，属于同登记来源。',
                           (['设置', 'A＋镜像', 'C objectness-only＋镜像', '完整 C＋镜像'], [
                               ['变化项', '仅声呐硬监督。', '仅加相机教师 objectness 蒸馏。', '加相机教师 objectness 与分类蒸馏。'],
                               ['主判据', '同 seed 的基线。', '两个 seed 均须同时提高 AP75 与同类 IoU≥.75 候选图数。', '按相同指标逐 seed 对照。'],
                           ], '移除整条 110049 后训练 2,601 对。新教师和学生均 COCO 初始化，50 轮、16,300 步，末轮 actual raw。'))


def localization_blocks(root):
    scale = read_json(root / FOLLOWUP / 'scale/results.json', {}) or {}
    rows = [[arm, label, item['slices'][key].get('n'), *score_cells(item['slices'][key], AP_EXTENDED)]
            for arm, item in sorted(scale.get('groups', {}).items())
            for key, label in [('small', '小框'), ('large', '大框')]]
    if rows:
        yield result_block('Train2655 · 同录音的小框与大框', ['末轮组别', '尺度档', '图数', *AP_EXTENDED], rows,
                           '同样的末轮预测按固定尺度子集复算。',
                           (['设置', '小框', '大框'], [
                               ['切片', '九条合格录音各自按原框面积比例选小端。', '同九条录音取大端。'],
                               ['评价', '共 239 张、原声呐坐标框。', '共 239 张、同一坐标规则。'],
                           ], '固定 Train2655 镜像 A/B/C/F 的两个 seed，各尺度内用同 seed 纯声呐 A 作基线。'))

    rows = []
    for path in ('flyby/scored/comparisons.json', 'flyby/scored-objectness/comparisons.json'):
        saved = (read_json(root / FOLLOWUP / path, {}) or {}).get('scores', {})
        for key, item in sorted(saved.items()):
            if path.startswith('flyby/scored-objectness') and not key.endswith('/c-obj'):
                continue
            for subset, label in [('holdout', '三类 flyby'), ('ordinary', '同类普通组')]:
                if item.get(subset):
                    rows.append([key, label, *score_cells(item[subset], AP_EXTENDED)])
    if rows:
        yield result_block('Train2091 · 三类 flyby 与 objectness 单项蒸馏', ['组别', '验证条件', *AP_EXTENDED], rows,
                           '三类 flyby 224 对；同类普通组按另一冻结清单评分。',
                           (['设置', 'A', 'B', 'C', 'C objectness-only'], [
                               ['蒸馏', '纯声呐硬监督。', '同模态声呐 KD。', '相机 objectness＋分类。', '只保留相机 objectness。'],
                               ['共同预算', '同 seed 13,100 步。', '同 A。', '同 A。', '使用同一冻结成员和对应基线。'],
                           ], '训练与 flyby 录音互斥，登记采集来源可重复。普通组与 flyby 的 mAP 来自不同子集。'))

    rows = []
    for seed in range(2):
        saved = (read_json(root / FOLLOWUP / f'bbox-kd/scores-seed-{seed}.json', {}) or {}).get('groups', {})
        for arm, group in saved.items():
            for scale, label in [('overall', '全部'), ('small', '小框')]:
                scores = group['scores'].get(scale, {})
                if scores:
                    rows.append([f'seed {seed}', arm, label, *score_cells(scores, AP_EXTENDED), scores.get('candidate90')])
    if rows:
        yield result_block('Train2315 · 同模态 KD 框项消融 · Val725', ['种子', '组别', '子集', *AP_EXTENDED, '同类 .90 候选图数'], rows,
                           '同 seed 末轮比较完整 B、去框 B 和纯声呐 A。仅框 B 有 seed 0。',
                           (['设置', 'A', '完整 B', '去框 B', '仅框 B'], [
                               ['监督项', '仅声呐硬损失。', '另加框、objectness 和分类 KD。', '保留两项响应 KD。', '仅加框 KD。'],
                               ['组数', 'seed 0/1。', 'seed 0/1。', 'seed 0/1。', 'seed 0，未追加复验。'],
                           ], 'RTX 5060 Ti，Train2315、Val725 原生框、各 14,500 步与末轮 actual raw。配对固定学生起点和同模态教师。'))

    external = read_json(root / FOLLOWUP / 'rgbs2k-brass/test-scored/summary.json', {}) or {}
    rows = [[arm, *score_cells(item['overall']), *score_cells(item['small']),
             item.get('small_iou75'), item.get('small_ideal', {}).get('AP75')]
            for arm, item in sorted(external.get('models', {}).items())]
    if rows:
        yield result_block('RGBS2K brass · 外部 272 对单实例', ['组别', *AP, '小框 mAP', '小框 AP50', '小框 AP75',
                           '小框同类 .75 候选图数', '小框理想排序 AP75'], rows,
                           '完整 272 对官方 Test 子集，训练类内面积比例固定 82 个小框。两种子方向不一致。',
                           (['设置', 'A 纯声呐', 'C 完整 CMOLD'], [
                               ['声呐输入', '作者发布的 SNR/Viss brass 图。', '与 A 相同，并读配对相机帧。'],
                               ['训练和教师', '官方 Train 内固定 856 训练、210 开发。', '同一训练成员的末轮 camera-only teacher 冻结，加入两项响应蒸馏。'],
                               ['预算与评测', '5090，seed 0/1，各 5,350 步。', '与 A 同预算；两端从单连通掩码取本模态原框。'],
                           ], '先固定四份末轮 raw，再用同一规则筛官方 Test。候选理想排序属于冻结预测诊断。'))


def load_research(workflow):
    root = Path(workflow)
    local = read_json(root / ALIGNMENT / 'results.json', {}) or {}
    snapshot = read_json(root / ALIGNMENT / 'progress.json', {}) or {}
    progress = None
    if snapshot.get('observed'):
        progress = dict(observed=snapshot['observed'], gpu=snapshot.get('gpu'),
                        running=snapshot.get('running'), pairs=len(local.get('pairs', [])),
                        active=[dict(arm=arm, epochs=item.get('epochs'), updates=item.get('updates'))
                                for arm, item in snapshot.get('active', {}).items()])
    comparisons = [*alignment_blocks(root, local), *loss_blocks(root), *pseudo_blocks(root),
                   *diagnostic_blocks(root), *localization_blocks(root), *train2655_blocks(root), *camera_blocks(root)]
    return progress, comparisons
