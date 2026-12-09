"""Leave out one registered recording or source at fixed Val725 endpoints."""
import argparse
from collections import Counter,defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from math import fsum
from pathlib import Path
from time import sleep
from zipfile import ZipFile

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE=Path(__file__).resolve().parent
FACTORIAL=HERE.parent/'factorial'
ROOT=HERE.parents[3]
EARLIER=HERE.parents[1]/'cmold-reproduction-gap/training/full-evidence.zip'
REGISTRY=ROOT/'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/recordings.json'
EXPECTED_GT='9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'
LOSSES=('native','eq21','eq23','eq21_23')
TOL=1e-9


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def grouping():
    with ZipFile(EARLIER) as z:
        data=z.read('sonar-data/sonar-val-coco.json')
    assert sha256(data).hexdigest()==EXPECTED_GT
    if (FACTORIAL/'val725-coco.json').is_file():
        assert digest(FACTORIAL/'val725-coco.json')==EXPECTED_GT
    registry=read(REGISTRY)
    gt=COCO()
    gt.dataset=json.loads(data)
    with redirect_stdout(StringIO()):
        gt.createIndex()
    assert len(gt.imgs)==len(gt.anns)==725
    ids=set(gt.imgs)
    targets={a['image_id']:a for a in gt.anns.values()}
    assert set(targets)==ids and all(not a['iscrowd'] and not a.get('ignore') for a in targets.values())
    recs,srcs=defaultdict(set),defaultdict(set)
    for iid,image in gt.imgs.items():
        rec,src=image['recording'],image['source_group']
        assert not registry[rec]['original_research_held_out'] and registry[rec]['source_group']==src
        recs[rec].add(iid)
        srcs[src].add(iid)
    assert len(recs)==9 and len(srcs)==4
    dropped={'all':set(),**{'recording/'+r:v for r,v in sorted(recs.items())},
                         **{'source/'+r:v for r,v in sorted(srcs.items())}}
    sets={key:sorted(ids-excluded) for key,excluded in dropped.items()}
    denominators={}
    for key, subset in sets.items():
        counts=Counter(targets[i]['category_id'] for i in subset)
        denominators[key]=dict(images=len(subset),count_by_category_id={str(c):counts[c] for c in gt.cats},
            retained_classes=sorted(counts),missing_classes=sorted(set(gt.cats)-set(counts)),
            denominator_classes=len(counts),images_sha256=sha256(json.dumps(subset,separators=(',',':')).encode()).hexdigest())
    return gt,sets,denominators


def measure(gt, rows, subsets, denom):
    with redirect_stdout(StringIO()):
        if rows:
            dt=gt.loadRes(rows)
        else:
            dt=COCO()
            dt.dataset={**gt.dataset,'annotations':[]}
            dt.createIndex()
        out={}
        for name,ids in subsets.items():
            ev=COCOeval(gt,dt,'bbox')
            ev.params.imgIds=ids
            ev.params.areaRng=ev.params.areaRng[:1]
            ev.params.areaRngLbl=['all']
            ev.params.maxDets=[100]
            ev.evaluate()
            ev.accumulate()
            precision=ev.eval['precision'][:,:,:,0,0]
            found=denom[name]['retained_classes']
            by_class={}
            for k,c in enumerate(ev.params.catIds):
                vals=precision[:,:,k]
                if c in found:
                    assert np.all(vals>=0)
                    by_class[str(c)]=float(vals.mean())
                else:
                    assert np.all(vals==-1)
                    by_class[str(c)]=None
            out[name]=dict(mAP=float(precision[precision>=0].mean()),class_AP=by_class)
    for name,s in out.items():
        cats=denom[name]['retained_classes']
        s['all_images_same_classes_mAP']=fsum(out['all']['class_AP'][str(c)] for c in cats)/len(cats)
        assert abs(s['mAP']-fsum(s['class_AP'][str(c)] for c in cats)/len(cats))<TOL
    return out


def arm_scores(name, primary, gt, subsets, denom, identity):
    archive=FACTORIAL/'evidence'/f'{name}.zip'
    assert digest(archive)==primary['evidence_sha256']
    cache=HERE/'arms'/f'{name}.json'
    if cache.is_file():
        current=read(cache)
        if current['archive_sha256']==primary['evidence_sha256'] and current['identity']==identity:
            return current
    with ZipFile(archive) as z:
        accepted=json.loads(z.read('accepted.json'))
        finished=json.loads(z.read('complete.json'))
        strict=json.loads(z.read('execution.json'))
        assert strict['strict'] and strict['cudnn_deterministic'] and not strict['benchmark']
        assert accepted['final_raw_sha256']==finished['live_raw_sha256']==primary['raw']
        assert accepted['initial']==primary['initial'] and accepted['order']==primary['order']
        assert f"{finished['hard_loss']}-{finished['arm']}-{finished['seed']}"==name
        assert finished['epochs']==200 and finished['updates']==52400
        raw=z.read('monitor_val_actual_raw_epoch200/predictions.json')
        assert sha256(raw).hexdigest()==finished['predictions_sha256']
        pred=json.loads(raw)
        assert all(p['image_id'] in gt.imgs and p['category_id'] in gt.cats for p in pred)
        scores=measure(gt,pred,subsets,denom)
        archive_metrics=json.loads(z.read('monitor_val_actual_raw_epoch200/metrics.json'))
        ap=scores['all']['mAP']
        assert max(abs(ap-val) for val in (archive_metrics['pooled']['mAP'],finished['pooled']['mAP'],
                    primary['scores']['200']['pooled']['mAP']))<TOL
        for c in gt.cats:
            entry=archive_metrics['per_class'][gt.cats[c]['name']]
            assert abs(entry['mAP']-scores['all']['class_AP'][str(c)])<TOL
    result=dict(name=name,identity=identity,archive_sha256=primary['evidence_sha256'],weight_sha256=primary['raw'],
                predictions_sha256=finished['predictions_sha256'],order=accepted['order'],initial=accepted['initial'],subsets=scores)
    cache.parent.mkdir(exist_ok=True)
    save(cache,result)
    return result


def changes(g):
    pairs=dict(eq21_at_native23=('eq21','native'),eq21_at_eq23=('eq21_23','eq23'),
               eq23_at_native21=('eq23','native'),eq23_at_eq21=('eq21_23','eq21'))
    out=dict(g)
    out.update({k:g[a]-g[b] for k,(a,b) in pairs.items() if a in g and b in g})
    if len(g)==4:
        out['interaction']=g['eq21_23']-g['eq21']-g['eq23']+g['native']
    return out


def sign(value):
    return 1 if value>TOL else -1 if value<-TOL else 0


def summarize(arms,denom):
    all_seeds={}
    for seed in (0,1):
        gains={}
        signatures={(row['order'],row['initial']) for name,row in arms.items() if name.endswith(f'-{seed}')}
        assert len(signatures)<=1
        for label,den in denom.items():
            paired={}
            for loss in LOSSES:
                a=arms.get(f'{loss}-a-{seed}');c=arms.get(f'{loss}-c-{seed}')
                if a is None or c is None:
                    continue
                av,cv=[r['subsets'][label] for r in (a,c)]
                paired[loss]=dict(subset=100*(cv['mAP']-av['mAP']),
                    same_class_comparator=100*(cv['all_images_same_classes_mAP']-av['all_images_same_classes_mAP']),
                    class_delta={str(k):100*(cv['class_AP'][str(k)]-av['class_AP'][str(k)]) for k in den['retained_classes']})
            obs=changes({k:v['subset'] for k,v in paired.items()})
            ref=changes({k:v['same_class_comparator'] for k,v in paired.items()})
            gains[label]=dict(gain_and_contrasts_pp=obs,full_images_same_classes_pp=ref,
                class_gain_and_contrasts_pp={str(c):changes({k:v['class_delta'][str(c)] for k,v in paired.items()})
                     for c in den['retained_classes']},
                flips=[k for k in obs if sign(obs[k])*sign(ref[k])==-1],
                zero_transitions=[k for k in obs if (sign(obs[k])==0)!=(sign(ref[k])==0)])
        report={}
        for group in ('recordings_three_classes','sources_three_classes','sources_missing_class'):
            eligible=[label for label,den in denom.items() if (
                (group.startswith('recordings') and label.startswith('recording/')) or
                (group.startswith('sources') and label.startswith('source/'))) and
                bool(den['missing_classes'])==group.endswith('missing_class')]
            report[group]={}
            for k in gains['all']['gain_and_contrasts_pp']:
                vals={n:gains[n]['gain_and_contrasts_pp'][k] for n in eligible}
                report[group][k]=dict(deletions=len(vals),range_pp=[min(vals.values()),max(vals.values())],
                    flipped=[n for n in vals if k in gains[n]['flips']],
                    zero_transitions=[n for n in vals if k in gains[n]['zero_transitions']])
        all_seeds[str(seed)]=dict(effects=gains,deletion_summary=report)
    return all_seeds


def preflight(gt,subsets,denom):
    import importlib.metadata
    gt_boxes=[dict(image_id=r['image_id'],category_id=r['category_id'],score=1.0,bbox=r['bbox']) for r in gt.anns.values()]
    checks={}
    for name,pred,want in (('perfect',gt_boxes,1.),('empty',[],0.)):
        s=measure(gt,pred,subsets,denom)
        err=max(abs(item['mAP']-want) for item in s.values())
        assert err<TOL
        checks[name]=dict(subsets=len(s),max_error=err)
    save(HERE/'preflight.json',dict(gt_sha256=EXPECTED_GT,protocol_sha256=digest(HERE/'protocol.md'),
         pycocotools=importlib.metadata.version('pycocotools'),categories=gt.dataset['categories'],
         synthetic_checks=checks,denominators=denom))


def report(result):
    labels=dict(native='G 原生',eq21='G 仅式 (21)',eq23='G 仅式 (23)',eq21_23='G 两式',
                eq21_at_native23='式 (21)，保留原框项',eq21_at_eq23='式 (21)，已改框项',
                eq23_at_native21='式 (23)，保留原分母',eq23_at_eq21='式 (23)，已改分母',interaction='两式交互')
    lines=['# 录音与采集来源对蒸馏增益的影响','',
        f"固定 Train2091 的 Val725，已独立完成 {result['accepted']}/16 份严格训练末轮预测的分组复算。"
        '每个 G 是同一 seed、同一硬损失下 C−A 的 mAP 百分点差。公式项表示对 G 的简单差，两式交互为 G双−G21−G23+G原生。','',
        '完整集的炸弹、迫击炮、燃烧弹 GT 数分别为 242、161、322。逐一去掉九条录音均保留三类。四次来源剔除的分母如下。','',
        '| 剔除来源 | 保留图数 | 炸弹 GT | 迫击炮 GT | 燃烧弹 GT | mAP 类别数 |',
        '|---|---:|---:|---:|---:|---:|']
    for k,d in result['denominators'].items():
        if not k.startswith('source/'):continue
        n=d['count_by_category_id']
        lines.append(f"| {k.split('/')[1]} | {d['images']} | {n['1']} | {n['2']} | {n['3']} | {d['denominator_classes']} |")
    lines+=['','来源 0010 与单条录音 171105 是相同删除集合。缺迫击炮或燃烧弹时该类 AP 在结果中为 null，按剩余两类等权报告 mAP。下表“缺类来源翻转”分别与完整 725 图的相同两类等权结果核对。录音、登记来源及优化随机种子具有不同的统计单位；这些范围描述固定开发集的构成敏感性。','']
    def fmt(x):return f'{x:+.2f}'
    def bounds(v):return ' 至 '.join(fmt(x) for x in v['range_pp'])
    def flips(v):
        names=[k.rsplit('/',1)[-1].split('_')[-1] for k in v['flipped']]
        zeros=[k.rsplit('/',1)[-1].split('_')[-1] for k in v['zero_transitions']]
        return ('、'.join(names) if names else '无')+('，至/自零 '+ '、'.join(zeros) if zeros else '')
    for s,r in result['seeds'].items():
        whole=r['effects']['all']['gain_and_contrasts_pp']
        if not whole: continue
        lines+=['## Seed '+s,'',
            '| 对比（百分点） | 完整集 | 删一录音范围 | 翻转录音 | 删来源三类范围 | 翻转三类来源 | 翻转缺类来源 |',
            '|---|---:|---|---|---|---|---|']
        d=r['deletion_summary']
        for k,full in whole.items():
            rec=d['recordings_three_classes'][k]
            src=d['sources_three_classes'][k]
            miss=d['sources_missing_class'][k]
            lines.append(f"| {labels[k]} | {fmt(full)} | {bounds(rec)} | {flips(rec)} | {bounds(src)} | {flips(src)} | {flips(miss)} |")
        lines+=['','| 删除缺类来源 | 对比 | 完整图、相同两类 | 删来源后相同两类 |',
                '|---|---|---:|---:|']
        for name in ('source/20230921-0012','source/20230921-0014'):
            item=r['effects'][name]
            for k,val in item['gain_and_contrasts_pp'].items():
                lines.append(f"| {name[7:]} | {labels[k]} | {fmt(item['full_images_same_classes_pp'][k])} | {fmt(val)} |")
        lines.append('')
    lines+=['[事前登记](protocol.md) · [14 种分母和合成控制](preflight.json) · '
            '[全部效应、翻转及各臂逐类 AP 入口](results.json) · [复算程序](evaluate.py)','',
            '从本目录运行 `python -B evaluate.py` 可处理新增、已获主队列验收的终点；`--watch` 会等候主队列新增证据，直至 16 组全部通过。']
    tmp=HERE/'README.partial'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    tmp.replace(HERE/'README.md')


def once(gt,subsets,denom,identity):
    source=FACTORIAL/'results.json'
    primary=read(source) if source.is_file() else {'accepted':0,'arms':{}}
    if primary['arms']:
        assert primary['gt_sha256']==EXPECTED_GT
    arms={k:arm_scores(k,v,gt,subsets,denom,identity) for k,v in sorted(primary['arms'].items())}
    assert len(arms)==primary['accepted']
    summary=summarize(arms,denom)
    result=dict(accepted=len(arms),identity=identity,category_names={str(k):v['name'] for k,v in gt.cats.items()},
                denominators=denom,arms={k:dict(cache=f'arms/{k}.json',archive_sha256=v['archive_sha256']) for k,v in arms.items()},
                seeds=summary)
    save(HERE/'results.json',result)
    report(result)
    print(f"{len(arms)} accepted endpoints; "+', '.join(
        f"seed {s} effects {len(v['effects']['all']['gain_and_contrasts_pp'])}" for s,v in summary.items()),flush=True)
    return len(arms)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    gt,subsets,denom=grouping()
    if args.preflight:
        preflight(gt,subsets,denom)
    identity=dict(gt_sha256=EXPECTED_GT,protocol_sha256=digest(HERE/'protocol.md'),script_sha256=digest(Path(__file__)),
                  registry_sha256=digest(REGISTRY))
    previous=None
    while True:
        status=FACTORIAL/'results.json'
        stamp=status.stat().st_mtime_ns if status.exists() else 0
        if previous!=stamp:
            count=once(gt,subsets,denom,identity)
            if count==16 or not args.watch:
                return
            previous=stamp
        sleep(45)


if __name__=='__main__':
    main()
