"""Score a completed 2,077-protocol sonar student on the frozen Test885 split.

The protocol lives in experiment/plans/cmold-2077-test885-score.md.  Every arm is
trained and selected on Train2077/Val725; this script only runs inference with the
weights a finished run already recorded, and replays Val725 first so the loaded
model is proven to be the one whose score is on record.  Test885 comes from the
6:2:2 recording split and keeps its own annotations, which are not the 2,077
annotation lineage (see the plan).  Scores are recorded, never used to choose.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules

from aodet.cuda_compat import install_nms_cpu_fallback
from camera_baseline_runtime import evaluate_val
from common import read, save, sha, template

SPLIT = Path('/mnt/d/agent_workspace/水下/声呐目标检测_workflow/DataSet/paired_scene_coverage_compact'
             '/recording-repartition/recording-pairs-6-2-2')
TEST_COCO_SHA256 = '52e3c4b49048ca515c3c3b3c49f5a9edd5524d198b264162ea7dcae9024cca97'
SOURCE_FREEZE_SHA256 = 'a5c24647cffc5679ca00970dacd088b1adc254083c95ca84cadd97a30b439476'
TEST_ROWS = 885
TEST_RECORDINGS = 13


def test_split():
    coco_path = SPLIT / 'sonar_test_coco.json'
    assert sha(coco_path) == TEST_COCO_SHA256, 'Test885 annotations are not the frozen copy'
    assert sha(SPLIT / 'freeze.json') == SOURCE_FREEZE_SHA256
    index_path = SPLIT / 'sonar-test-dataset.json'
    rows = read(index_path)
    coco = read(coco_path)
    assert len(rows) == len(coco['images']) == len(coco['annotations']) == TEST_ROWS
    assert len({r['recording'] for r in rows}) == TEST_RECORDINGS
    assert [r['sample_id'] for r in rows] == [i['sample'] for i in coco['images']]
    assert [r['coco_sonar_image_id'] for r in rows] == [i['id'] for i in coco['images']]
    return index_path, coco_path


def load_student(name):
    done = read(name / 'complete.json')
    assert done['epochs'] == 200 and done['updates'] == 52000
    weights = Path(done['weights'])
    assert sha(weights) == done['raw_sha256']
    assert sha(Path(done['config'])) == done['config_sha256']
    cfg = Config.fromfile(done['config'], import_custom_modules=False)
    assert cfg.model.camera_head is None and cfg.model.fused_sonar_head is None
    settings = cfg.model.test_cfg
    assert (settings.score_thr, settings.nms.iou_threshold, settings.max_per_img) == (.01, .65, 100)
    return done, cfg, weights, raw_state(weights)


def raw_state(weights):
    return torch.load(weights, map_location='cpu', weights_only=True)['state_dict']


def score(model, spec, index, gt, count, destination):
    loader_spec = deepcopy(spec)
    loader_spec.dataset.ann_file = str(index)
    loader_spec.sampler = dict(type='DefaultSampler', shuffle=False)
    loader_spec.update(num_workers=0, persistent_workers=False, drop_last=False)
    loader = Runner.build_dataloader(loader_spec, seed=0)
    coco = read(gt)
    expected = {row['id'] for row in coco['images']}
    assert len(loader.dataset) == len(coco['images']) == len(expected) == len(coco['annotations']) == count
    seen = []

    class SonarAdapter:
        def eval(self):
            model.eval()

        def test_step(self, batch):
            samples = model.test_step(batch)['sonar_uncoupled']
            for sample in samples:
                image_id = sample.coco_image_id
                assert image_id in expected and image_id not in seen
                seen.append(image_id)
                pred = sample.pred_instances
                assert len(pred) <= 100
                assert torch.isfinite(pred.bboxes).all() and torch.isfinite(pred.scores).all()
                assert ((0 <= pred.labels) & (pred.labels < 3)).all()
            return {'camera': samples}

    result = evaluate_val(SonarAdapter(), loader, gt, destination)
    assert set(seen) == expected and len(seen) == count
    assert result['counts']['images'] == result['counts']['gt'] == count
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', type=lambda p: Path(p).resolve())
    parser.add_argument('--run-dir', type=lambda p: Path(p).resolve(), default=Path.cwd())
    args = parser.parse_args()
    name = args.name
    run_dir = args.run_dir
    out = name / 'test885'
    assert not out.exists(), f'{out} already exists: a recorded test score is never recomputed or overwritten'
    register_all_modules()
    index, gt = test_split()
    done, cfg, weights, state = load_student(name)
    # The C/D/E training loaders carry a paired camera dataset.  run.py's val() builds the
    # sonar-only loader from the A template for every arm; the scorer does the same, and uses
    # the arm's own model and test_cfg.
    spec = deepcopy(template('a').train_dataloader)
    assert spec.dataset.type == 'SceneSingleModalDataset'
    reference = template('a').model
    assert cfg.model.type == reference.type
    for key in ('sonar_backbone', 'sonar_neck'):
        ours, theirs = dict(cfg.model[key]), dict(reference[key])
        for module in (ours, theirs):
            module.pop('init_cfg', None)  # the runner drops init_cfg before loading weights
        assert ours == theirs, key
    assert tuple(spec.dataset.pipeline[1].sonar_size) == (640, 640) and spec.dataset.pipeline[1].keep_ratio
    assert spec.dataset.pipeline[-1].type == 'SceneFixedCanvas'
    model = MODELS.build(cfg.model)
    model.load_state_dict(state, strict=True)
    model.cuda().eval()
    install_nms_cpu_fallback()
    with torch.no_grad():
        replay = score(model, spec, run_dir / 'source/sonar-data/sonar-val-dataset.json',
                       run_dir / 'source/sonar-data/sonar-val-coco.json', 725, Path('/tmp') / f'test885-val-replay-{name.name}')
        for key, value in done['scores'].items():
            assert abs(replay['pooled'][key] - value) < 1e-9, (key, replay['pooled'][key], value)
        result = score(model, spec, index, gt, TEST_ROWS, out)
    save(out / 'completion.json', dict(
        arm=done['arm'], seed=done['seed'], protocol='Train2077/Val725 selection, 200 epochs, actual raw',
        weights=str(weights), raw_sha256=done['raw_sha256'], config_sha256=done['config_sha256'],
        val725_recorded=done['scores'], val725_replayed=replay['pooled'],
        test_count=result['counts'], test_coco_sha256=TEST_COCO_SHA256,
        test_index_sha256=sha(index), source_freeze_sha256=SOURCE_FREEZE_SHA256,
        evaluator_sha256=sha(Path(__file__)), metrics_sha256=sha(out / 'metrics.json'),
        predictions_sha256=sha(out / 'predictions.json'),
        annotation_lineage='Test885 keeps the 6:2:2 annotations; Train2077/Val725 use the reviewed/pseudo-label lineage',
        viewed='Test885 was scored once after this run finished; the score is recorded and not used for selection'))
    print(json.dumps(dict(name=name.name, test={k: round(100 * v, 2) for k, v in result['pooled'].items() if k in ('mAP', 'AP50', 'AP75')}), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
