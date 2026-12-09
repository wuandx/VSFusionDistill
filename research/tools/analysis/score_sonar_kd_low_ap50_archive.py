"""Check the same candidate-versus-ranking question on archived Val445."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from pycocotools.coco import COCO

from prepare_scene_baselines import dump, sha
from score_sonar_kd_development import iou, read, score


def run(args):
    with redirect_stdout(StringIO()):
        gt = COCO(str(args.gt))
    records = read(args.recordings)
    assert not any(records[i['recording']]['original_research_held_out'] for i in gt.imgs.values())
    assert len(gt.imgs) == len(gt.anns) == 445
    annotations = {a['image_id']: a for a in gt.anns.values()}
    groups = {'all': set(gt.imgs)}
    for item in gt.imgs.values():
        groups.setdefault(item['recording'], set()).add(item['id'])
    models = {}
    for name, folder in (('a', 'a-sonar'), ('c', 'b-cmold')):
        stage = args.archive / folder / 'train/monitor_val_actual_raw_epoch050'
        predictions = read(stage / 'predictions.json')
        scores = read(stage / 'metrics.json')['pooled']
        assert all(row['image_id'] in gt.imgs for row in predictions)
        ideal = []
        best = defaultdict(float)
        for row in predictions:
            image_id = row['image_id']
            a = annotations[image_id]
            value = iou(row['bbox'], a['bbox']) if a['category_id'] == row['category_id'] else 0.
            best[image_id] = max(value, best[image_id])
            ideal.append(dict(row, score=value))
        result = {key: dict(n=len(members), raw=score(gt, predictions, members), ranked=score(gt, ideal, members),
                            same75=sum(best[i] >= .75 for i in members), same90=sum(best[i] >= .90 for i in members))
                  for key, members in groups.items()}
        assert all(abs(result['all']['raw'][k] - scores[k]) < 1e-9 for k in ('mAP', 'AP50', 'AP75'))
        models[name] = dict(prediction_sha256=sha(stage / 'predictions.json'), splits=result)
    dump(args.output, dict(gt_sha256=sha(args.gt), groups=models))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('gt', 'recordings', 'archive', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    run(parser.parse_args())
