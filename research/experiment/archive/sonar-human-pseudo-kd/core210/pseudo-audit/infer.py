"""Run both accepted Core86/Core210 weights over the exact same 1,881 images."""
from copy import deepcopy
from pathlib import Path
import argparse
from collections import Counter
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run

from mmdet.registry import MODELS
import torch


def scope():
    split = run.read(run.SPLIT)
    core86, core210 = run.read(run.CORE86), run.read(run.CORE210)
    assert run.sha(run.SPLIT) == core86['train2091_freeze_sha256'] == core210['train2091_freeze_sha256']
    assert run.sha(run.CORE86) == core210['core86_sha256']
    smaller = {i['sample'] for i in core86['images']}
    larger = {i['sample'] for i in core210['images']}
    assert len(smaller) == 86 and len(larger) == 210 and smaller <= larger
    train = set(split['membership']['train'])
    assert len(train) == 2091 and larger <= train
    samples = sorted(train - larger)
    assert len(samples) == 1881 and set(samples).isdisjoint(split['membership']['val'])
    assert set(samples).isdisjoint(split['membership']['holdout'])
    rows = {r['image']['sample']: r for r in split['modalities']['sonar']['train']}
    assert set(rows) == train
    return samples, rows


def predict(model, loader, expected_ids):
    visited, boxes = [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            for ds in model.test_step(batch)['sonar_uncoupled']:
                image_id = int(ds.metainfo['coco_image_id'])
                visited.append(image_id)
                pred = ds.pred_instances.cpu()
                for b, score, cls in zip(pred.bboxes.tolist(), pred.scores.tolist(), pred.labels.tolist(), strict=True):
                    assert cls in (0, 1, 2) and 0 <= score <= 1
                    boxes.append(dict(image_id=image_id, bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],
                                      score=score, category_id=cls+1))
    assert visited == expected_ids and len(set(visited)) == len(expected_ids)
    return visited, boxes


def infer(cache, samples, rows, outputs, releases, label_fingerprints):
    torch.set_num_threads(4)
    expected_ids = [rows[s]['image']['id'] for s in samples]
    manifest = run.stage(cache.resolve(), 'inference', samples, rows)
    assert all(r['boxes_sonar'] == [[0,0,1,1]] and r['labels_sonar'] == [0]
               for r in run.read(manifest))
    outputs.mkdir(parents=True, exist_ok=True)
    run.save(outputs/'membership.json', dict(samples=samples, image_ids=expected_ids,
             split_sha256=run.sha(run.SPLIT), **label_fingerprints, input_sha256=run.sha(manifest)))
    run.register_all_modules()
    config_model = None
    info = {}
    for name, release in releases.items():
        meta = run.read(release/'complete.json')
        weight, config = release/'raw.pth', release/'config.py'
        assert run.sha(weight) == meta['weight_sha256'] and run.sha(config) == meta['config_sha256']
        assert meta['updates'] == 550 and meta['nms_backend'] == run.NMS_BACKEND
        assert meta['labels_sha256'] == label_fingerprints.get(f'{name}_sha256', meta['labels_sha256'])
        cfg = run.Config.fromfile(str(config), import_custom_modules=False)
        assert cfg.model.test_cfg == dict(max_per_img=100, min_bbox_size=0,
                        nms=dict(iou_threshold=.65, type='nms'), nms_pre=1000, score_thr=.01)
        if config_model is None:
            config_model = cfg.model
        assert config_model == cfg.model
        run.import_modules_from_strings(**cfg.custom_imports)
        spec = deepcopy(cfg.train_dataloader)
        spec.dataset.ann_file = str(manifest)
        spec.sampler = dict(type='DefaultSampler', shuffle=False)
        loader = run.Runner.build_dataloader(spec, seed=0)
        model = MODELS.build(cfg.model)
        model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True)['state_dict'], strict=True)
        model.cuda()
        run.install_nms_cpu_fallback()
        visited, boxes = predict(model, loader, expected_ids)
        run.save(outputs/f'{name}-candidates.json', boxes)
        run.save(outputs/f'{name}-visited.json', visited)
        info[name] = dict(images=len(visited), predictions=len(boxes),
                          predictions_sha256=run.sha(outputs/f'{name}-candidates.json'),
                          weight_sha256=run.sha(weight), config_sha256=run.sha(config))
        print(f'{name}: verified visits to {len(visited)} images', flush=True)
        del model, loader
    run.save(outputs/'inference.json', dict(models=info, nms_backend=run.NMS_BACKEND,
             gpu=torch.cuda.get_device_name(), recordings=len(Counter(rows[s]['image']['recording'] for s in samples))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    args = parser.parse_args()
    samples, rows = scope()
    releases = {name: HERE.parent / 'evidence' / name for name in ('core86', 'core210')}
    infer(args.cache, samples, rows, HERE / 'evidence', releases, {'core210_sha256': run.sha(run.CORE210)})


if __name__ == '__main__':
    main()
