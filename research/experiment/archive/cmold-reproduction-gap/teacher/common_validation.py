"""Check recording membership and rescore the archived camera common-panel intervention."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
from evaluate import evaluate, fingerprint, load, META, ROOT, PAIR_SET, DATA
from pycocotools.coco import COCO

HERE = Path(__file__).resolve().parent
REVIEWS = Path('DataSet/reviews')
RUN = Path('runs/recording-paper-scale')
FIRST = 'camera-first-paired-1800'
MATCHED = 'camera-first-paired-matched'
REEXTRACTED = 'camera-first-paired-reextracted'


def main():
    registry = load(META)
    train = (PAIR_SET / 'camera_train_coco.json', REVIEWS / 'grenade_paired_camera_expansion/camera_train_coco.json')
    held = {im['recording'] for p in train for im in load(p)['images']}
    val = [PAIR_SET / 'camera_val_coco.json', DATA / 'bomb-val-test-swap-4787/camera_val_coco.json']
    members = {}
    for name, path in zip(('2655', '4787'), val):
        members[name] = {im['sample']: im['recording'] for im in load(path)['images']
                         if im['recording'] not in held and not registry[im['recording']]['original_research_held_out']}
    shared = set(members['2655']) & set(members['4787'])
    evidence = dict(train_agnostic_eligible_recordings={k: dict(Counter(v.values())) for k, v in members.items()},
                    shared_samples=sorted(shared), inputs={p.as_posix(): fingerprint(p) for p in (*train, *val, META)})
    assert not shared
    views = [(FIRST, FIRST, 'first_original'), (MATCHED, MATCHED + '/common-val-parent', 'first_common'),
             (MATCHED, MATCHED, 'matched_common'), (MATCHED, REEXTRACTED, 'reextracted_common')]
    scores, sets = {}, {}
    for dataset, predictions, name in views:
        base = REVIEWS / dataset
        training = REVIEWS / (FIRST if name.startswith('first') else predictions) / 'camera-train-dataset.json'
        gt_path = base / 'camera-val-coco.json'
        rows_path = base / 'camera-val-dataset.json'
        rows = load(rows_path)
        train_rows = load(training)
        assert all(not registry[row['recording']]['original_research_held_out'] for row in rows)
        for key in ('recording', 'sample_id', 'source_image_sha256'):
            assert {r[key] for r in rows}.isdisjoint({r[key] for r in train_rows})
        gt = COCO(str(ROOT / gt_path))
        vals = {row['sample_id']: row for row in rows}
        annotations = {a['image_id']: a for a in gt.anns.values()}
        assert len(rows) == len(gt.imgs) == len(annotations) == 600
        sets[name] = {im['sample']: (vals[im['sample']]['source_image_sha256'], im['width'], im['height'],
                                     annotations[im['id']]['category_id'], tuple(annotations[im['id']]['bbox']))
                      for im in gt.imgs.values()}
        node = RUN / predictions / 'monitor_val_actual_raw_epoch050'
        pred = node / 'predictions.json'
        metrics = node / 'metrics.json'
        original = load(metrics)['pooled']
        if (ROOT / pred).is_file():
            predictions_data = load(pred)
            evidence['inputs'][pred.as_posix()] = fingerprint(pred)
        else:
            with ZipFile(HERE / 'common-val-predictions.zip') as bundle:
                payload = bundle.read(name + '.json')
            evidence['inputs'][f'common-val-predictions.zip/{name}.json'] = sha256(payload).hexdigest()
            predictions_data = json.loads(payload)
        result = evaluate(gt, predictions_data, set(gt.imgs))
        error = max(abs(original[k] - v) for k, v in result['metrics'].items())
        assert error < 1e-9
        scores[name] = dict(**result, archived_max_error=error, recordings=sorted({r['recording'] for r in rows}))
        for path in (training, gt_path, rows_path, metrics):
            evidence['inputs'][path.as_posix()] = fingerprint(path)
    common = sets['first_common']
    shared = set(sets['first_original']) & set(common)
    assert len(shared) == 500 and all(sets['first_original'][s] == common[s] for s in shared)
    assert common == sets['matched_common'] == sets['reextracted_common']
    source_receipt = RUN / FIRST / 'train-status.json'
    common_receipt = RUN / MATCHED / 'common-val-parent/identity.json'
    first_weight = load(source_receipt)['raw_sha256']
    assert first_weight == load(common_receipt)['parent_raw_sha256']
    evidence['same_weight_sha256'] = first_weight
    evidence['inputs'].update({p.as_posix(): fingerprint(p) for p in (source_receipt, common_receipt)})
    differences = {}
    for key, (reference, alternate) in {'change_validation_only': ('first_original', 'first_common'),
            'change_training_on_common': ('first_common', 'matched_common'),
            'replace_300_training_frames_on_common': ('matched_common', 'reextracted_common')}.items():
        diff = lambda field: {k: 100 * (n - scores[reference][field][k]) for k, n in scores[alternate][field].items()}
        differences[key] = dict(metrics_pp=diff('metrics'), by_iou_pp=diff('ap_by_iou'))
    evidence.update(historical_development=scores, shared_unchanged_images=len(shared), differences=differences)
    (HERE / 'common-validation.json').write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
