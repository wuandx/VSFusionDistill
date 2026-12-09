"""Current development table. Filter the two inherited holdout recordings before scoring."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from rescore import HERE, ROOT, METRICS, payload, score


def filter_gt(original, allowed):
    return dict(original, images=[i for i in original['images'] if i['id'] in allowed],
                annotations=[a for a in original['annotations'] if a['image_id'] in allowed])


def recording_check(gt, rows, reference, ids):
    with redirect_stdout(StringIO()):
        g=COCO()
        g.dataset=gt
        g.createIndex()
        ev=COCOeval(g,g.loadRes([r.copy() for r in rows]),'bbox')
        ev.params.imgIds=sorted(ids)
        ev.params.catIds=sorted({a['category_id'] for a in gt['annotations'] if a['image_id'] in ids})
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return max(abs(float(ev.stats[index])-reference[key]) for key,index in METRICS.items())


def main():
    registry, reg_source=payload(ROOT/'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/recordings.json')
    original=json.loads((HERE/'results.json').read_bytes())
    arms={k:v for k,v in original['arms'].items() if k.startswith(('val445/','flyby224/'))}
    for v in arms.values():
        gt=json.loads((ROOT/v['inputs']['gt']['path']).read_bytes())
        assert all(not registry[im['recording']]['original_research_held_out'] for im in gt['images'])
    with ZipFile(HERE/'val885-inputs.zip') as bundle:
        whole, gsrc=payload('gt.json',bundle)
        selected={i['id'] for i in whole['images'] if not registry[i['recording']]['original_research_held_out']}
        assert len(selected)==725
        gt=filter_gt(whole,selected)
        recordings=sorted({i['recording'] for i in gt['images']})
        assert len(recordings)==9
        for seed in (0,1):
            for method in ('a','c','a-flip','c-flip'):
                key=f'seed-{seed}/{method}'
                predictions,psrc=payload(key+'/predictions.json',bundle)
                reference,msrc=payload(key+'/metrics.json',bundle)
                rows=[p for p in predictions if p['image_id'] in selected]
                data=score((gt,gsrc),(rows,psrc),None,725)
                errors={rec:recording_check(gt,rows,reference['per_recording'][rec]['metrics'],
                        {im['id'] for im in gt['images'] if im['recording']==rec}) for rec in recordings}
                assert max(errors.values())<1e-7
                data.update(reference=msrc,max_per_recording_error=errors)
                arms['val725/'+key]=data
    (HERE/'permitted-results.json').write_text(json.dumps(dict(
        registry=reg_source, validation_recordings=recordings, arms=arms),indent=2)+'\n')


if __name__=='__main__':
    main()
