from contextlib import redirect_stdout
from io import StringIO
import math
from statistics import median
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from release import DATA,EXP,OUT,digest,read,save
from prepare import ROOT

METRICS=('mAP','AP50','AP75','AP90')
LABELS=dict(existing='现有审核框',mixed='核心集＋伪标签',viewer='历史 Train2655 镜像')

def evaluate(reference,predictions):
    with redirect_stdout(StringIO()):
        gt=COCO(str(reference)); ids=set(gt.getImgIds())
        ds=[p.copy() for p in predictions if p['image_id'] in ids]
        ev=COCOeval(gt,gt.loadRes(ds),'bbox')
        ev.evaluate();ev.accumulate();ev.summarize()
    precision=ev.eval['precision'][8,:,:,0,2]
    assert math.isclose(ev.params.iouThrs[8],.9)
    return dict(zip(METRICS,map(float,(ev.stats[0],ev.stats[1],ev.stats[2],precision[precision>=0].mean()))))

def main():
    lock=read(OUT/'lock.json')
    assert digest(DATA/'sonar_val_coco.json')==lock['source_sha256']
    assert digest(EXP/'freeze.json')==lock['freeze_sha256']
    for filename,h in lock['files'].items():assert digest(OUT/filename)==h
    prev=read(EXP/'ai-styles/scores.json')
    results=dict(lock_sha256=digest(OUT/'lock.json'),prediction_sha256={},scores={},delta_pp={},interaction_pp={})
    for cond in LABELS:
        for seed in (0,1):
            groups={}
            for arm in ('a','c'):
                name=f'{cond}-{arm}-{seed}'
                if cond=='viewer':
                    path=ROOT/f'runs/sonar-teacher-cmold-2655/ap50-followup/scale/predictions/seed-{seed}-{arm}-flip.json'
                else:path=EXP/'evidence'/name/'predictions.json'
                assert digest(path)==prev['inputs'][name]
                predictions=read(path)
                results['prediction_sha256'][name]=digest(path)
                scores={k:evaluate(OUT/file,predictions) for k,file in [('old','old-53.coco.json'),('v1','continuous-echo-53-v1.coco.json')]}
                assert all(abs(scores['old'][m]-prev['scores'][name]['original'][m])<1e-12 for m in METRICS)
                results['scores'][name]=groups[arm]=scores
            results['delta_pp'][f'{cond}-{seed}']={ref:{m:100*(groups['c'][ref][m]-groups['a'][ref][m]) for m in METRICS} for ref in ('old','v1')}
    for seed in (0,1):
        results['interaction_pp'][seed]={r:{m:results['delta_pp'][f'mixed-{seed}'][r][m]-results['delta_pp'][f'existing-{seed}'][r][m] for m in METRICS} for r in ('old','v1')}
    save(OUT/'scores.json',results)
    audit=read(OUT/'changes.json');n=sum(bool(r['changed_edges']) for r in audit)
    ratios=[r['final_xywh'][2]*r['final_xywh'][3]/(r['old_xywh'][2]*r['old_xywh'][3]) for r in audit]
    lines=['# 连续可见主体回波 · 53 张开发帧复评','',
           f'由助手逐张目视复核，旧框保留 {len(audit)-n} 张，另存修订 {n} 张。原图、类别、成员和冻结预测一致。每个模型的旧框分数均在同一 53 张上对回上次存档。表格中的 AP 以百分数表示，C−A 以百分点表示；差值按未舍入分数计算。','',
           '[逐帧对照旧框和修订框](index.html) · [完整修订版 COCO](continuous-echo-53-v1.coco.json) · [仅调整的框](changed-only.coco.json) · [原始 53 张 COCO](old-53.coco.json) · [逐帧决策与坐标](changes.json) · [判定口径](protocol.md) · [复算数据与指纹](scores.json)','',
           f"面积缩小 {sum(v<1 for v in ratios)} 张、扩大 {sum(v>1 for v in ratios)} 张，逐图新旧面积比中位数 {median(ratios):.3f}。有 {sum(r['confidence']=='低' for r in audit)} 张边界判读信心较低，仍按预定口径全部计分。",'',
           'COCO 中图像路径沿用冻结的 6:2:2 数据包根目录。修订属于开发参考框，由此前看过同批诊断的助手复核。该批图按录音和框大小分层抽取；两个种子仅作同条件对比。','']
    for title,conditions in [('本机 382 对训练的纯声呐 A 与相机蒸馏 C',('existing','mixed')),('补充 · 历史 Train2655 镜像权重，同一 53 张',('viewer',))]:
        lines += [f'## {title}','','| 训练标签或历史配方 | seed | 模型 | 修订 mAP@[.5:.95] | AP50 | AP75 | AP90 |','|---|---:|---|---:|---:|---:|---:|']
        for cond in conditions:
            for s in (0,1):
                for arm in ('a','c'):
                    v=results['scores'][f'{cond}-{arm}-{s}']['v1']
                    lines.append(f"| {LABELS[cond]} | {s} | {arm.upper()} | "+' | '.join(f'{100*v[m]:.2f}' for m in METRICS)+' |')
        lines+=['','| 训练标签或历史配方 | seed | 评分框 | C−A mAP | C−A AP50 | C−A AP75 | C−A AP90 |','|---|---:|---|---:|---:|---:|---:|']
        for cond in conditions:
            for s in (0,1):
                for k,label in [('old','旧框'),('v1','修订框')]:
                    v=results['delta_pp'][f'{cond}-{s}'][k]
                    lines.append(f"| {LABELS[cond]} | {s} | {label} | "+' | '.join(f'{v[m]:+.2f}' for m in METRICS)+' |')
        lines.append('')
    lines+=['## 更换训练标签带来的蒸馏收益变化','','同一个 seed 下，用混合训练标签的 C−A 减去现有训练标签的 C−A。','',
            '| seed | 评分框 | mAP | AP50 | AP75 | AP90 |','|---:|---|---:|---:|---:|---:|']
    for s in (0,1):
        for k,label in [('old','旧框'),('v1','修订框')]:
            v=results['interaction_pp'][s][k]
            lines.append(f'| {s} | {label} | '+' | '.join(f'{v[m]:+.2f}' for m in METRICS)+' |')
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':main()
