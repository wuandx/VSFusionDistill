"""Collect accepted arms, independently score all Val725 checkpoints, and factor the effects."""
import base64
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from manage import HERE, REMOTE, bash

KEYS=('mAP','AP50','AP75','APsmall','APmedium','APlarge','AR1','AR10','AR100','ARsmall','ARmedium','ARlarge')
LOSSES=('native','eq21','eq23','eq21_23')
STEPS=(50,100,150,200)


def fetch(folder, names):
    assert ' ' not in folder and all('..' not in n and ' ' not in n and not n.startswith('/') for n in names)
    packed=base64.b64decode(bash(f"set -eo pipefail\ncd {folder}\ntar -czf - {' '.join(names)} | base64 -w0"))
    with tarfile.open(fileobj=BytesIO(packed),mode='r:gz') as tf:
        assert set(names)==set(tf.getnames())
        return {n:tf.extractfile(n).read() for n in names}


def dump(path, obj):
    tmp=path.with_suffix('.partial')
    tmp.write_bytes((json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
    tmp.replace(path)


def score(gt, rows):
    with redirect_stdout(StringIO()):
        if rows:
            dt=gt.loadRes(rows)
        else:
            dt=COCO()
            dt.dataset=dict(gt.dataset,annotations=[])
            dt.createIndex()
        ev=COCOeval(gt,dt,'bbox')
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return dict(zip(KEYS,map(float,ev.stats),strict=True))


def arm_archive(name, accepted):
    bundles=HERE/'evidence'
    bundles.mkdir(exist_ok=True)
    target=bundles/(name+'.zip')
    if target.is_file():
        return target
    assert accepted['attempt'].startswith('attempt-') and accepted['attempt'][8:].isdigit()
    names=['complete.json','execution.json','objective.json','resolved_config.py','contract.json','initial.json','orders.jsonl']
    if '-c-' in name:
        names.append('kd.jsonl')
    for epoch in STEPS:
        names.extend(f'monitor_val_actual_raw_epoch{epoch:03d}/{fn}' for fn in ('predictions.json','metrics.json'))
    blobs=fetch(f"{REMOTE}/{name}/{accepted['attempt']}", names)
    blobs['accepted.json']=(json.dumps(accepted,indent=2)+'\n').encode()
    tmp=target.with_suffix('.partial')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for filename,raw in blobs.items():
            z.writestr(filename,raw)
    with ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(target)
    return target


def summarize(name, bundle, accepted, gt, freeze):
    with ZipFile(bundle) as z:
        get=lambda p:json.loads(z.read(p))
        assert z.testzip() is None and get('accepted.json')==accepted
        end,execution,obj=get('complete.json'),get('execution.json'),get('objective.json')
        loss,arm,seed=name.split('-')
        assert (end['hard_loss'],end['arm'],end['seed'])==(loss,arm,int(seed))
        assert end['epochs']==200 and end['updates']==52400 and end['schedule_epochs']==200
        assert end['live_raw_sha256']==accepted['final_raw_sha256'] and end['kd_threshold']==.10
        assert end['split_sha256']==freeze['split_sha256'] and end['ledgers']==freeze['ledgers']
        assert end['prior_cfg_sha256']==freeze['configs'][f'{arm}-{seed}']
        assert end['protocol_sha256']==freeze['files']['protocol.md']
        assert execution['worker_sha256']==freeze['files']['worker.py']
        assert end['worker_sha256']==freeze['original_worker_sha256']==execution['original_worker_sha256']
        assert execution['strict'] and execution['cudnn_deterministic'] and not execution['benchmark']
        assert execution['cublas_workspace']==':4096:8'
        expected_box=('linear',1.) if loss in ('eq23','eq21_23') else ('square',5.)
        assert (obj['bbox_mode'],obj['bbox_weight'])==expected_box
        assert obj['obj_normalizer']==('Nall' if loss in ('eq21','eq21_23') else 'Npos')
        order=z.read('orders.jsonl')
        rows=[json.loads(line) for line in order.splitlines()]
        assert [v['epoch'] for v in rows]==list(range(1,201)) and all(v['count']==2091 for v in rows)
        assert sha256(order).hexdigest()==accepted['order'] and get('initial.json')['student_sha256']==accepted['initial']
        result=dict(initial=accepted['initial'],order=accepted['order'],raw=accepted['final_raw_sha256'],
                    objective=obj,teacher=end['teacher_sha256'],scores={},evidence_sha256=sha256(bundle.read_bytes()).hexdigest())
        if arm=='c':
            assert end['teacher_sha256']==freeze['teacher_sha256']
            visits=pairs=active=0
            first=None
            kd=[json.loads(line) for line in z.read('kd.jsonl').splitlines()]
            assert [row['epoch'] for row in kd]==list(range(1,201))
            for e in kd:
                batches=e['batches']
                sums=list(map(sum,zip(*batches,strict=True)))
                assert len(batches)==262 and sums[:5]==[2091,e['pairs'],e['active'],e['student_candidates'],e['with_teacher']]
                if first is None:
                    first=next((262*(e['epoch']-1)+i for i,b in enumerate(batches,1) if b[2]>0),None)
                visits+=sums[0];pairs+=sums[1];active+=sums[2]
            result['kd']=dict(visits=visits,pairs=pairs,active=active,first_active_step=first)
        for e in STEPS:
            source=f'monitor_val_actual_raw_epoch{e:03d}/'
            m=get(source+'metrics.json')
            p=z.read(source+'predictions.json')
            if e==200:
                assert sha256(p).hexdigest()==end['predictions_sha256']
            actual=score(gt,json.loads(p))
            error=max(abs(x-m['pooled'][k]) for k,x in actual.items())
            assert m['counts']['images']==m['counts']['gt']==725 and error<1e-9
            result['scores'][e]=dict(pooled=actual,error=error,counts=m['counts'])
        return result


def contrasts(by_name):
    result={}
    for seed in (0,1):
        if not all(f'{loss}-{arm}-{seed}' in by_name for loss in LOSSES for arm in ('a','c')):
            continue
        arms=[by_name[f'{loss}-{arm}-{seed}'] for loss in LOSSES for arm in ('a','c')]
        assert len({row['initial'] for row in arms})==len({row['order'] for row in arms})==1
        seed_result={}
        for epoch in STEPS:
            measures={}
            for k in KEYS:
                cells={arm:{loss:by_name[f'{loss}-{arm}-{seed}']['scores'][epoch]['pooled'][k] for loss in LOSSES}
                       for arm in ('a','c')}
                if any(x<0 for row in cells.values() for x in row.values()):
                    measures[k]=None
                    continue
                gains={loss:100*(cells['c'][loss]-cells['a'][loss]) for loss in LOSSES}
                def contrasts_pp(v):
                    return dict(eq21_at_native23=v['eq21']-v['native'],eq21_at_eq23=v['eq21_23']-v['eq23'],
                                eq23_at_native21=v['eq23']-v['native'],eq23_at_eq21=v['eq21_23']-v['eq21'],
                                interaction=v['eq21_23']-v['eq21']-v['eq23']+v['native'])
                measures[k]=dict(gains_pp=gains,gain_contrasts_pp=contrasts_pp(gains),
                       **{arm+'_contrasts_pp':contrasts_pp({loss:100*v for loss,v in row.items()})
                          for arm,row in cells.items()})
            seed_result[epoch]=measures
        result[seed]=seed_result
    return result


if __name__=='__main__':
    state=json.loads(bash(f'cat {REMOTE}/queue-status.json'))
    freeze=json.loads((HERE/'preflight.json').read_bytes())
    if not state['complete']:
        print('0 accepted')
    else:
        path=HERE/'val725-coco.json'
        if not path.is_file():
            path.write_bytes(fetch('/root/wzl/sonar-ap50-flyby/sonar-data',['sonar-val-coco.json'])['sonar-val-coco.json'])
        with redirect_stdout(StringIO()):
            gt=COCO(str(path))
        assert len(gt.imgs)==len(gt.anns)==725
        assert sorted({im['recording'] for im in gt.imgs.values()})==freeze['recordings']['val']
        arms={name:summarize(name,arm_archive(name,record),record,gt,freeze) for name,record in state['complete'].items()}
        result=dict(accepted=len(arms),gt_sha256=sha256(path.read_bytes()).hexdigest(),arms=arms,comparisons_pp=contrasts(arms))
        dump(HERE/'results.json',result)
        print('independently verified',len(arms),'arms; completed seeds',list(result['comparisons_pp']))
