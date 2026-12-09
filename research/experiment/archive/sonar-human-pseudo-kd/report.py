"""Turn the paired COCO scores into a readable local result sheet."""
from pathlib import Path
import json
import os
from prepare import DATA

METRICS=('mAP','AP50','AP75','AP90')
LABELS={'existing':'现有审核框','mixed':'非人工核心集＋声呐伪标签','viewer':'历史浏览页'}


def score_table(doc,reference):
    lines=['| 训练标签 | seed | 模型 | mAP@[.5:.95] | AP50 | AP75 | AP90 |',
           '|---|---:|---|---:|---:|---:|---:|']
    for seed in (0,1):
        for condition in ('existing','mixed'):
            for arm in ('a','c'):
                values=doc['scores'].get(f'{condition}-{arm}-{seed}',{}).get(reference)
                if values:
                    row=' | '.join(f'{100*values[m]:.2f}' for m in METRICS)
                    lines.append(f'| {LABELS[condition]} | {seed} | {arm.upper()} | {row} |')
    lines+=['','| seed | C−A（百分点） | mAP@[.5:.95] | AP50 | AP75 | AP90 |',
            '|---:|---|---:|---:|---:|---:|']
    for seed in (0,1):
        for condition in ('existing','mixed','interaction'):
            if condition=='interaction':
                values=doc['interaction_pp'].get(seed,{}).get(reference)
                name='混合标签的 C−A 减去现有标签的 C−A'
            else:
                values=doc['kd_delta_pp'].get(f'{condition}-{seed}',{}).get(reference)
                name=LABELS[condition]
            if values:
                row=' | '.join(f'{values[m]:+.2f}' for m in METRICS)
                lines.append(f'| {seed} | {name} | {row} |')
    return lines


def write_report(doc,folder:Path):
    human=doc['mode']=='human'
    lines=['# 双人复标评分' if human else '# 旧声呐框上的开发诊断','']
    if human:
        counts=doc['localizability']
        common=doc['human_iou']['n']
        lines.append(f"54 张中，两人均可画框 {common} 张，仅 R1 可画 {counts.get('box/unlocatable',0)} 张，仅 R2 可画 {counts.get('unlocatable/box',0)} 张，两人均无法定位 {counts.get('unlocatable/unlocatable',0)} 张。")
        if common:
            iou=doc['human_iou']
            lines+=['',f"共同可画样本的两人框 IoU 中位数为 {iou['median']:.3f}，低于 .75 的占 {100*iou['below75']:.1f}%，低于 .90 的占 {100*iou['below90']:.1f}%。",
                    '', '| 人工边界选择 | R1 纳入 / 排除 / 其他 | R2 纳入 / 排除 / 其他 |','|---|---|---|']
            for key,label in [('shadow','声影'),('scatter','边缘散射'),('inferred','推断出的不可见部分')]:
                values=[]
                for role in ('R1','R2'):
                    c=doc['rater_conventions'][role][key]
                    yes,no=c.get('是',0),c.get('否',0)
                    values.append(f'{yes} / {no} / {sum(c.values())-yes-no}')
                lines.append(f'| {label} | {values[0]} | {values[1]} |')
        lines+=['','以下三份参考均使用两人共同可画的相同样本及冻结预测。类别沿用已有登记，本轮由人独立判断边界。若共同可画样本未覆盖三个类别，则不计算预定的三类 pooled AP。']
    else:
        lines+=['本表使用 9 条开发录音中分层抽取的 54 张及已有声呐框。独立人工评分将在 R1 与 R2 交卷后另行生成。']
    lines+=['','A 为纯声呐，C 为相机教师蒸馏后的声呐学生。AP 以百分数表示。AP50 为补充诊断。正的交互值表示采用混合训练标签后，C 相对 A 的收益增大。']
    for ref in (('R1','R2','original') if human else ('original',)):
        label='旧声呐框' if ref=='original' else ref+' 独立人工框'
        lines+=['',f'## {label}','',*score_table(doc,ref)]
    if human:
        lines+=['','## 更换标注者后的蒸馏收益变化','','同一预测由 R1 换为 R2 后，C−A 的变化量如下，单位为百分点。','',
                '| 对照 | seed | mAP@[.5:.95] | AP50 | AP75 | AP90 |','|---|---:|---:|---:|---:|---:|']
        for key,values in doc['R2_minus_R1_KD_delta_pp'].items():
            kind,seed=key.split('-')
            row=' | '.join(f'{values[m]:+.2f}' for m in METRICS)
            lines.append(f'| {LABELS[kind]} | {seed} | {row} |')
    source='human-scores.json' if human else 'original-scores.json'
    lines+=['',f'[逐组评分与预测指纹]({source}) · [实验条件与样本口径](README.md)']
    output=folder/('human-summary.md' if human else 'original-summary.md')
    temp=output.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    temp.replace(output)


def write_view(folder,freeze,references,top_predictions,human):
    expected=[f'{condition}-{arm}-{seed}' for seed in (0,1)
              for condition in ('existing','mixed') for arm in ('a','c')]
    if not all(name in top_predictions for name in expected):
        return
    frames=[]
    for sample in freeze['val']:
        row=freeze['rows'][sample]
        sonar=row['sonar']
        frames.append(dict(sample=sample,recording=row['rec'],category=row['cat'],size=sonar['size'],
            src=Path(os.path.relpath(DATA/sonar['path'],folder)).as_posix(),
            references={name:boxes.get(sample) for name,boxes in references.items()},
            predictions={name:top_predictions[name].get(row['image_id']) for name in expected}))
    template=(Path(__file__).parent/'review-template.html').read_text(encoding='utf-8')
    payload=json.dumps(frames,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    out=folder/('human-prediction-review.html' if human else 'prediction-review.html')
    out.write_text(template.replace('__FRAMES__',payload),encoding='utf-8')


def write_style_report(doc,folder):
    agreement=doc['style_iou']
    counts=doc['localizability']
    paired=doc['paired_iou'].values()
    lines=['# 两种 AI 画框风格对冻结预测的影响','',
           '两名独立 AI agent 各看同一批 54 张去标识声呐图，分别按主体紧框（R1）和可见范围框（R2）作答。次序不同，均无旧框和预测提示。第二种口径允许有连续证据的弱边缘、散射及可辨声影。原始坐标按原图宽高的百分比提交，转换到原图像素后评分。两种口径各只有一名 agent，观察值同时包含风格、定位判断和画框误差。','',
           f"共同可定位 {agreement['n']} 张，仅紧框可定位 {counts.get('box/unlocatable',0)} 张，仅可见范围框可定位 {counts.get('unlocatable/box',0)} 张，均弃标 {counts.get('unlocatable/unlocatable',0)} 张。"]
    if agreement['n']:
        lines+=['',f"两框 IoU 中位数 {agreement['median']:.3f}，达到 .75 的有 {sum(v>=.75 for v in paired)} 张，达到 .90 的有 {sum(v>=.90 for v in paired)} 张，完全不相交的有 {sum(v==0 for v in paired)} 张。逐张计算可见范围框 / 紧框的面积比，中位数为 {doc['extent_over_tight_area_median']:.2f}。"]
    lines+=['','| 边界判断（54 张） | 紧框：是 / 否 / 其他 | 可见范围框：是 / 否 / 其他 |','|---|---|---|']
    for key,label in [('shadow','计入声影'),('scatter','计入边缘散射'),('inferred','计入推断的不可见部分'),('cut','图像边缘截断')]:
        cells=[]
        for role in ('R1','R2'):
            c=doc['rater_conventions'][role][key]
            yes,no=c.get('是',0),c.get('否',0)
            cells.append(f'{yes} / {no} / {sum(c.values())-yes-no}')
        lines.append(f'| {label} | {cells[0]} | {cells[1]} |')
    lines+=['','评分只使用两者都能画框的相同帧。类别沿用已有登记；旧框亦在同一交集重算。两种子的 8 个本地学生均使用冻结预测。mAP、AP50、AP75、AP90 以百分数表示，差值以百分点表示。',
            '', '## 换成可见范围框后，C−A 改变多少','',
            '| 训练标签 | seed | mAP@[.5:.95] | AP50 | AP75 | AP90 |','|---|---:|---:|---:|---:|---:|']
    for key,values in doc['R2_minus_R1_KD_delta_pp'].items():
        kind,seed=key.split('-')
        if kind=='viewer':continue
        row=' | '.join(f'{values[m]:+.2f}' for m in METRICS)
        lines.append(f'| {LABELS[kind]} | {seed} | {row} |')
    for ref,label in [('R1','主体紧框'),('R2','可见范围框'),('original','同一批帧的旧框')]:
        lines+=['',f'## {label}','',*score_table(doc,ref)]
    lines+=['','[逐帧切换和叠加两套参考框](prediction-review.html) · [完整分数、分录音及框大小统计](scores.json) · [实验条件](../README.md)']
    (folder/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
