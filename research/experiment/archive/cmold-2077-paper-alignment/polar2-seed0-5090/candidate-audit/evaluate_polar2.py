"""Measure frozen-candidate localization limits on polar2 Val725."""
import argparse
import base64
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2]
PRIOR = ARCHIVE / 'cmold-reproduction-gap/training'
sys.path.insert(0, str(PRIOR))
from viewer_candidate_gap import select_ideal
from evaluate import evaluate, iou

REMOTE = Path('/root/wzl/cmold-2077-polar2-seed0')
SSH = ['ssh','-T','-i',str(Path.home()/'.ssh/id_5090'),'-o','IdentitiesOnly=yes',
       '-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes',
       'Administrator@workstation.example.invalid']


def decode_remote(path):
    assert path.is_relative_to(REMOTE)
    retrieve = ['wsl.exe','-d','Ubuntu-22.04','-u','root','--exec','base64','-w0',str(path)]
    encoded = subprocess.check_output(SSH + retrieve, timeout=45)
    return base64.b64decode(encoded.strip(), validate=True)


def read(path):
    return json.loads(path.read_bytes())


def digest(contents):
    return sha256(contents).hexdigest()


def diagnostic(gt, targets, archived, predictions):
    image_ids = set(targets)
    assert all(r['image_id'] in image_ids and r['category_id'] in gt.cats
               and min(r['bbox'][2:]) > 0 for r in predictions)
    reranked = []
    best_any = defaultdict(float)
    best_same = defaultdict(float)
    for row in predictions:
        image_id = row['image_id']
        target = targets[image_id]
        overlap = iou(row['bbox'],target['bbox'])
        best_any[image_id] = max(best_any[image_id],overlap)
        same = row['category_id'] == target['category_id']
        if same:
            best_same[image_id] = max(best_same[image_id],overlap)
        reranked.append(dict(row,score=overlap if same else 0))
    same = select_ideal(predictions,targets,False)
    any_class = select_ideal(predictions,targets,True)
    groups = {
        'actual':predictions,
        'rerank_only':reranked,
        'same_class':same,
        'any_class':any_class,
    }
    scores = {name:evaluate(gt,rows,image_ids) for name,rows in groups.items()}
    err = max(abs(v-archived[k]) for k,v in scores['actual']['metrics'].items())
    assert err < 1e-10

    class_ids = {c:[i for i,row in targets.items() if row['category_id']==c] for c in gt.cats}
    assert all(class_ids.values())

    def covered(values, ids, threshold):
        return sum(values.get(i,0) >= threshold for i in ids)

    recall_grid = COCOeval(iouType="bbox").params.recThrs
    coverage = {}
    for t in (.50,.75,.90):
        label = str(round(100*t))
        n_same = covered(best_same,image_ids,t)
        n_any = covered(best_any,image_ids,t)
        coverage[label] = dict(same_class=n_same, any_class=n_any,
                               only_wrong_class=n_any-n_same, no_candidate=725-n_any)
        for values, oracle in [(best_same,'same_class'),(best_any,'any_class')]:
            for category, ids in class_ids.items():
                hits = covered(values,ids,t)
                # COCO samples 101 equally spaced recall points including endpoints.
                attainable = (recall_grid <= hits / len(ids)).mean() if hits else 0
                observed = scores[oracle]['per_class_ap_by_iou'][gt.cats[category]['name']][label]
                assert abs(observed-attainable) < 1e-10

    return dict(
        predictions=len(predictions),actual_max_abs_error=err,scores=scores,coverage=coverage,
        median_best_iou=dict(same_class=median(best_same.get(i,0) for i in image_ids),
                             any_class=median(best_any.get(i,0) for i in image_ids)),
        categories={gt.cats[c]['name']:len(ids) for c,ids in class_ids.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    archived = read(HERE.parent / 'results.json')['endpoints']
    contents = decode_remote(REMOTE/'source/sonar-data/sonar-val-coco.json')
    assert all(digest(contents) == a['gt_sha256'] for a in archived.values())
    gt = COCO()
    gt.dataset = json.loads(contents)
    with redirect_stdout(StringIO()):
        gt.createIndex()
    targets = {r['image_id']:r for r in gt.dataset['annotations']}
    assert len(targets) == len(gt.imgs) == len(gt.dataset['annotations']) == 725
    assert len(gt.cats) == 3 and set(targets)==set(gt.imgs)
    assert len({r['recording'] for r in gt.imgs.values()}) == 9
    assert all(not a['iscrowd'] and not a.get('ignore') for a in targets.values())
    result = dict(gt_sha256=digest(contents), protocol_sha256=digest((HERE/'protocol.md').read_bytes()),
                  images=725,recordings=9,arms={})
    for arm in ('a-0','c-0'):
        meta = read(HERE.parent / 'evidence' / f'{arm}-complete.json')
        folder = Path(meta['weights']).parent/'val'
        prediction_bytes = decode_remote(folder/'predictions.json')
        assert digest(prediction_bytes) == archived[arm]['predictions_sha256'] == meta['predictions_sha256']
        ids = json.loads(decode_remote(folder/'evaluated-ids.json'))
        assert len(ids) == len(set(ids)) == 725 and set(ids) == set(targets)
        report = diagnostic(gt,targets,archived[arm]['scores'],json.loads(prediction_bytes))
        report['predictions_sha256'] = digest(prediction_bytes)
        result['arms'][arm] = report
        print(arm, {k:v['metrics'] for k,v in report['scores'].items()}, report['coverage'],flush=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
