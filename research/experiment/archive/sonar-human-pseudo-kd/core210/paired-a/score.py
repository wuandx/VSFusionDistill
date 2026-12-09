"""Independently verify both exports and score the frozen 725-image validation set."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from mmengine.config import Config
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from prepare import ARMS, EVIDENCE, HERE, ROOT, freeze, read, sha

GT=ROOT/'experiment/archive/cmold-single-loss/factorial/val725-coco.json'


def score(folder):
    with redirect_stdout(StringIO()):
        gt=COCO(str(GT))
        ids=sorted(gt.getImgIds())
        assert read(folder/'evaluated-ids.json')==ids and len(ids)==725
        detections=read(folder/'predictions.json')
        assert detections and all(d['image_id'] in gt.imgs and d['category_id'] in gt.cats for d in detections)
        api=COCOeval(gt,gt.loadRes(detections),'bbox')
        api.params.imgIds=ids
        api.params.maxDets=[1,10,100]
        api.evaluate()
        api.accumulate()
        api.summarize()
    classes={}
    for i,cat in enumerate(api.params.catIds):
        classes[gt.cats[cat]['name']]={}
        for t in (.50,.75):
            j=list(api.params.iouThrs).index(t)
            v=api.eval['precision'][j,:,i,0,-1]
            classes[gt.cats[cat]['name']][f'AP{int(t*100)}']=float(v[v>-1].mean())
    return dict(zip(('mAP','AP50','AP75'),map(float,api.stats[:3]),strict=True),per_class=classes,
                predictions=len(detections))


def declared_train(cfg,arm,meta,inputs,evidence=EVIDENCE):
    p=Path(cfg.train_dataloader.dataset.ann_file)
    assert sha(p)==meta['train_sha256']
    actual=read(p)
    label_file=evidence/f'{arm}-labels.coco.json'
    assert sha(label_file)==inputs['label_sha256s'][arm]
    expected=read(label_file)
    assert [r['sample_id'] for r in actual]==inputs['members']
    by_id={a['image_id']:a for a in expected['annotations']}
    for s,im in zip(actual,expected['images'],strict=True):
        gt=by_id[im['id']]
        assert s['sample_id']==im['sample'] and s['boxes_sonar']==[gt['bbox']]
        assert s['labels_sonar']==[gt['category_id']-1] and s['fp_camera'] is None
    return [{k:v for k,v in row.items() if k not in ('boxes_sonar','labels_sonar')} for row in actual]


def main():
    assert sha(GT)=='9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'
    manifest=EVIDENCE/'inputs.json'
    inputs=read(manifest)
    info,scores,orders,recipes,staged={},{},{},{},{}
    for arm in ARMS:
        out=EVIDENCE/arm
        info[arm]=read(out/'complete.json')
        meta=info[arm]
        assert meta['inputs_sha256']==sha(manifest) and meta['updates']==11650 and meta['epochs']==50
        assert read(out/'progress.json')==dict(epoch=50,steps=11650)
        for file,k in [('recipe.py','recipe_sha256'),('raw.pth','raw_sha256'),('predictions.json','predictions_sha256')]:
            assert sha(out/file)==meta[k]
        orders[arm]=[read(out/'orders'/f'epoch-{i:02d}.json') for i in range(1,51)]
        cfg=Config.fromfile(str(out/'recipe.py'),import_custom_modules=False)
        staged[arm]=declared_train(cfg,arm,meta,inputs)
        recipes[arm]=cfg.to_dict()
        recipes[arm].pop('work_dir')
        recipes[arm]['train_dataloader']['dataset'].pop('ann_file')
        scores[arm]=score(out)
    a,b=ARMS
    assert orders[a]==orders[b] and recipes[a]==recipes[b] and staged[a]==staged[b]
    assert all(info[a][k]==info[b][k] for k in ('inputs_sha256','val_sha256','checkpoint_sha256','initial_sha256','gpu','nms'))
    delta={key:100*(scores[b][key]-scores[a][key]) for key in ('AP50','AP75','mAP')}
    class_delta={k:{metric:100*(scores[b]['per_class'][k][metric]-scores[a]['per_class'][k][metric])
                       for metric in ('AP50','AP75')} for k in scores[a]['per_class']}
    result=dict(arms=scores,delta_core210_points=delta,delta_class_points=class_delta,gt_sha256=sha(GT),
                training=dict(images=1863,epochs=50,updates=11650,seed=0,class_changes=inputs['class_changes'],
                              initial_sha256=info[a]['initial_sha256'],gpu=info[a]['gpu']))
    freeze(HERE/'results.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
