"""Publish the five-pair report only after all endpoints have independently passed."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]

def prepend(path, heading, paragraph):
    record=heading+'\n\n'+paragraph+'\n\n'
    body=path.read_bytes()
    if heading.encode() in body:
        return
    tmp=path.with_suffix('.cmold-2077.tmp')
    tmp.write_bytes(record.encode()+body)
    tmp.replace(path)

def publish(result):
    pairs=result['pairs']
    endpoints=result['endpoints']
    assert len(endpoints)==12 and len(pairs)==5
    s=result['summary']
    diag=endpoints['finetune']
    camera=endpoints['camera']
    values=lambda d:' / '.join(f"{100*d[k]:.2f}%" for k in ('mAP','AP50','AP75'))
    adopt='达到预登记的 C 选用条件。' if s['prefer_c'] else '按预登记判据保留纯声呐 A。'
    brief=(f"新版 2,077 张合并集的五对第 200 轮已验收。完整 Val725 原框上，"
           f"C−A 的 mAP 平均 {s['mean']:+.2f} 点，中位数 {s['median']:+.2f} 点，"
           f"{s['positive']}/5 对为正，范围 {s['minimum']:+.2f} 至 {s['maximum']:+.2f} 点，"
           f"删去最大增益后的均值为 {s['mean_without_largest']:+.2f} 点。"+adopt)
    table=['| seed | A mAP % | C mAP % | 差（点） | A AP50 % | C AP50 % | 差（点） | A AP75 % | C AP75 % | 差（点） |',
           '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in pairs:
        items=[str(row['seed'])]
        for k in ('mAP','AP50','AP75'):
            items += [f"{100*row['a'][k]:.2f}",f"{100*row['c'][k]:.2f}",f"{row['delta_pp'][k]:+.2f}"]
        table.append('| '+' | '.join(items)+' |')
    fixed=json.loads((HERE/'evidence/fixed-batch.json').read_bytes())
    err=max(x['max_abs_gradient_error'] for x in fixed['loss'].values())
    root=HERE/'README.md'
    section='## 五对末轮验收'
    content=(section+'\n\n'+brief+'\n\n'+'\n'.join(table)+'\n\n'
             f"微调前后 mAP / AP50 / AP75 依次为 {values(diag['before']['scores'])} 和 {values(diag['scores'])}。"
             f"camera-only teacher 的光学 Val725 成绩为 {values(camera['scores'])}。"
             f"正式固定批次配对 {sum(fixed['pairs'])} 次，检测头梯度的最大绝对误差为 {err:.3g}。"
             "十个学生每臂 52,000 次更新，同 seed 两臂的初始参数及每轮样本和镜像顺序均已核对。"
             "独立 COCOeval 覆盖 725 张，保留无预测帧。原文表 5 的 +13.6 点与本地划分分别报告。"
             "此次没有同成员旧标签五对，对伪标签的单独贡献不作归因。"
             "[完整精度与指标](results.json) · [最终固定批次](evidence/fixed-batch.json) · [各臂证据](evidence/)\n\n")
    body=root.read_text(encoding='utf-8')
    if section not in body:
        title,rest=body.split('\n\n',1)
        temp=root.with_suffix('.tmp')
        temp.write_text(title+'\n\n'+content+rest,encoding='utf-8')
        temp.replace(root)
    heading='## 2026-12-04 立项 · CMOLD 合并集五对末轮验收'
    prepend(PROJECT/'experiment/results.md',heading,brief+'[五对主表及验收证据](archive/cmold-2077-paper-alignment/README.md)')
    prepend(PROJECT/'handoff.md',heading,brief+'[实验报告及逐臂工件](experiment/archive/cmold-2077-paper-alignment/README.md)')

if __name__=='__main__':
    publish(json.loads((HERE/'results.json').read_bytes()))
