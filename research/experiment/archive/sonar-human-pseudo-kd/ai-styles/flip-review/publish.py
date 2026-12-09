"""Publish the observed per-frame judgments alongside the immutable hit comparisons."""
import json
import os
from collections import Counter
from audit import DATA,GROUPS,OUT,REFS,read

def link(row):
    return f"[{row['sample']}](index.html#{row['sample']})"

def main():
    rows=read(OUT/'cases.json')
    notes={k:(tags,obs) for k,tags,obs in (line.split('|',2) for line in (OUT/'observations.txt').read_text('utf8').splitlines())}
    changed=[r for r in rows if r['events']]
    assert set(notes)=={r['sample'] for r in changed}
    for r in changed:
        r['tags'],r['note']=notes[r['sample']]
        r['src']=os.path.relpath(DATA/r['source'],OUT).replace(os.sep,'/')
    html=(OUT/'view.html.in').read_text('utf8').replace('__DATA__',json.dumps(changed,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    (OUT/'index.html').write_text(html,encoding='utf8')
    totals=Counter(t for tags,_ in notes.values() for t in tags.split('、'))
    lines=['# 换框命中翻转的逐帧复核','',
        '[打开逐帧原图、三参考框及 A/C 对照](index.html) · [冻结比较与逐样本数据](cases.json) · [两种 AI 风格的 pooled AP](../README.md)','',
        '53 张共同可画的开发帧，现有 / 混合训练标签 × seed 0 / 1。每个学生取已冻结的最高分预测，类别正确且 IoU 达阈值才算命中。无预测或首框错类计未命中。AP 使用全部预测和置信度排序，逐帧首框命中回答的是另一个问题。只在同一训练条件和 seed 内比较 A/C。','',
        '| 阈值 | 三套参考中任意一对使命中改变 | 其中 A 独中与 C 独中直接互换 | 仅比较紧框与范围框，任一命中改变 | 其中直接互换 |',
        '|---|---:|---:|---:|---:|']
    for t in (.75,.90):
        def count(swap=False,ai=False):
            return sum(any(e['t']==t and (not swap or e['swap']) and (not ai or e['refs']==['tight','extent']) for e in r['events']) for r in rows)
        lines.append(f'| {t:.2f} | {count()} | {count(True)} | {count(ai=True)} | {count(True,True)} |')
    lines+=['',f'按图去重，两个阈值合计 {len(changed)} 张改变，其余 {len(rows)-len(changed)} 张均未改变。每张已查看原始声呐灰度、三套参考框和四个条件的 A/C 叠框。下列视觉判断来自本轮助手复看。','',
        '## 建议采用的标注口径','',
        '主框围住可辨认的连续主体回波。先沿主体亮脊向两端追踪，再向两侧确定与主体连贯的可见外缘；虽弱但能连续追到的边缘计入。对离散亮点、隔开且归属不清的平行纹、细长拖迹和声影，记录现象并从主框中排除。主体到达图边时贴图边截断；只有回波渐隐时，以最后能可靠追踪的位置结束，并登记边界不确定。无法定位主体时登记不可定位。','',
        '保留原标注版本，把连续性证据不足的图送复核；可用同录音前后图帮助区分主体和弱边。先在开发录音上锁定规则，再将同一口径用于训练和评价。','',
        '另对 7 张关键帧复看同一开发录音中最近的前、后可用图，只纳入编号相差最多 35 的图。120912_0775 的主弧在前后图都能沿到逐渐变弱的尾段；160146_1131 下方亮点在邻图也有对应纹理，但与亮弧仍隔开。101416_0168 的上端亮头在最近两侧均可确认，支持将该端点纳入主框。101622_0179 下方的细竖带也持续可见，仅凭重复出现仍不能确定其物理归属。邻图只用于目视旁证，评分仍限原 53 张。[七组同位置裁片](neighbor-check.png)','',
        '## 从这些帧能判断什么','',
        '目视标签可重叠，计数为 '+ '、'.join(f'{k} {v} 张' for k,v in totals.most_common())+'。这些是变化帧中的描述，不能解释成全库错标率，也不能由单帧确定回波的物理来源。','',
        '在现有训练标签下，有 4 张两个种子的 A/C 首框均类别正确，且 C 在全部三参考上的 IoU 都高于 A；反方向有 3 张。混合训练标签下相应为 2 张、7 张。判据只要求方向一致，无最小效应量。逐图还需看补回的是主体，还是增加了背景。','',
        '## .75 直接互换的四张图','',
        '| 帧 | 条件 | 参考与命中（旧 / 紧 / 范围） | A IoU（旧 / 紧 / 范围） | C IoU（旧 / 紧 / 范围） |','|---|---|---|---|---|']
    for r in rows:
        for g in GROUPS:
            if not any(e['swap'] and e['t']==.75 and e['group']==g for e in r['events']):continue
            pair=r['models'][g]
            states=[''.join(a.upper() for a,p in pair.items() if p['correct'] and p['overlaps'][k]>=.75) or '无' for k in REFS]
            vals=[' / '.join(f"{pair[a]['overlaps'][k]:.3f}" for k in REFS) for a in ('a','c')]
            lines.append(f"| {link(r)} | {g} | {' / '.join(states)} | {vals[0]} | {vals[1]} |")
    lines+=['','existing 为现有审核框，mixed 为非人工核心集＋伪标签，末位是 seed。','',
        '## 全部变化帧','',
        '最后一列依次对应现有框 seed 0、现有框 seed 1、混合框 seed 0、混合框 seed 1。A 或 C 表示两者类别均对且该模型在三套参考上的定位 IoU 都更高；“随框”表示排序随参考变化或有平局；“类别”表示至少一个首框错类或缺失。','',
        '| 帧（点击看图） | 变化阈值 | 逐张观察 | 三参考定位方向 |','|---|---|---|---|']
    for r in changed:
        ts=' / '.join(f'{t:.2f}' for t in sorted({e['t'] for e in r['events']}))
        verdict=' / '.join({'class_or_miss':'类别','mixed':'随框'}.get(r['robust'][g],r['robust'][g]) for g in GROUPS)
        lines.append(f"| {link(r)} | {ts} | {r['note']} | {verdict} |")
    lines+=['','两个阈值均无命中变化的帧为 '+ '、'.join(r['sample'] for r in rows if not r['events'])+'。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':main()
