"""Run the YOLOX-S core-size comparison using the archived Core86 configuration."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import islice
import json
from math import ceil
from pathlib import Path
import shutil

import torch
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.registry import LOOPS
from mmengine.runner import Runner, EpochBasedTrainLoop
from mmengine.utils import import_modules_from_strings

from cpu_nms import install

NMS_BACKEND = install()

from mmdet.utils import register_all_modules

from aodet.cuda_compat import install_nms_cpu_fallback
from aodet.torch_load_compat import trusted_torch_load
from scene_baseline_runtime import equal_state, identified_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
SPLIT = ROOT / 'runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json'
REVIEW = ROOT / 'DataSet/reviews/sonar-human-pseudo-kd'
CORE86 = REVIEW / 'core96/assistant-review-v1/train2091-core86.coco.json'
CORE210 = REVIEW / 'core210/train2091-core210.coco.json'
CORE420 = REVIEW / 'core420/train2091-core420.coco.json'
OLD = HERE.parent / 'train2091-core86/evidence/initial'
GT = HERE.parents[1] / 'cmold-single-loss/factorial/val725-coco.json'
UPDATES = 550


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def stage(folder, name, samples, refs, labels=None):
    (folder / 'sonar').mkdir(parents=True, exist_ok=True)
    staged = []
    for sample in samples:
        reference = refs[sample]
        im = reference['image']
        src = DATA / im['file_name']
        dest = folder / 'sonar' / src.name
        if not dest.exists():
            shutil.copyfile(src, dest)
        assert sha(dest) == reference['bytes']
        box, cat = labels[sample] if labels is not None else ([0, 0, 1, 1], 1)
        assert 0 <= box[0] < box[0] + box[2] <= im['width']
        assert 0 <= box[1] < box[1] + box[3] <= im['height']
        staged.append(dict(sample_id=sample, recording=im['recording'], role=name, scene_id='sonar',
                           width=im['width'], height=im['height'], fp_camera=None,
                           fp_sonar=str(dest.relative_to(folder)), boxes_camera=[], boxes_sonar=[box],
                           labels_camera=[], labels_sonar=[cat-1], deg_level='d0', deg_seed=0,
                           coco_sonar_image_id=im['id']))
    out = folder / (name + '.json')
    save(out, staged)
    return out


@LOOPS.register_module()
class CoreBudgetEpochLoop(EpochBasedTrainLoop):
    def __init__(self, runner, dataloader, max_epochs, max_updates):
        super().__init__(runner, dataloader, max_epochs=max_epochs)
        assert max_epochs == ceil(max_updates / len(self.dataloader))
        self._max_iters = max_updates

    def run_epoch(self):
        self.runner.call_hook('before_train_epoch')
        self.runner.model.train()
        for i, batch in enumerate(islice(self.dataloader, self.max_iters - self._iter)):
            self.run_iter(i, batch)
        self.runner.call_hook('after_train_epoch')
        self._epoch += 1


class VisitAudit(Hook):
    def __init__(self, out, labels, expected_initial=None):
        self.out, self.labels = out, labels
        self.expected_initial = expected_initial
        self.seen = Counter()
        self.checked = set()

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        if runner.iter == 0:
            h = sha256()
            for name, value in runner.model.state_dict().items():
                h.update(name.encode())
                h.update(value.detach().cpu().numpy().tobytes())
            initial = h.hexdigest()
            save(self.out / 'initial.json', initial)
            assert self.expected_initial is None or initial == self.expected_initial
        self.seen.update(data_batch['sample_id'])
        for sample, data_sample in zip(data_batch['sample_id'], data_batch['data_samples_sonar'], strict=True):
            if sample not in self.checked:
                bbox, cat = self.labels[sample]
                assert data_sample.gt_instances.labels.tolist() == [cat - 1], sample
                sx, sy = data_sample.metainfo['scale_factor']
                x, y, w, h = bbox
                restored = [x * sx, y * sy, (x + w) * sx, (y + h) * sy]
                observed = data_sample.gt_instances.bboxes[0].tolist()
                assert max(abs(a-b) for a, b in zip(restored, observed, strict=True)) < .001, sample
                self.checked.add(sample)

    def after_train_epoch(self, runner):
        save(self.out / 'progress.json', dict(epoch=runner.epoch+1, steps=runner.iter))


def predict(model, cfg, val, ids, out):
    spec = deepcopy(cfg.train_dataloader)
    spec.dataset.ann_file = str(val)
    spec.sampler = dict(type='DefaultSampler', shuffle=False)
    loader = Runner.build_dataloader(spec, seed=0)
    install_nms_cpu_fallback()
    boxes, visited = [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            for ds in model.test_step(batch)['sonar_uncoupled']:
                image_id = int(ds.metainfo['coco_image_id'])
                visited.append(image_id)
                p = ds.pred_instances.cpu()
                for b, score, c in zip(p.bboxes.tolist(), p.scores.tolist(), p.labels.tolist(), strict=True):
                    boxes.append(dict(image_id=image_id, bbox=[b[0], b[1], b[2]-b[0], b[3]-b[1]],
                                      score=score, category_id=c+1))
    assert visited == ids and len(set(visited)) == 725
    save(out / 'evaluated-ids.json', visited)
    save(out / 'predictions.json', boxes)


def train(work, checkpoint, name, label_path, release, expected_initial=None):
    split, labels = read(SPLIT), read(label_path)
    assert sha(SPLIT) == labels['train2091_freeze_sha256']
    assert sha(CORE86) == '468ca594352844bd347495e4360d36089f4855445b75788620355947401131e3'
    assert sha(GT) == '9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'
    assert sha(checkpoint) == '4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760'
    originals = read(CORE86)
    assert labels['annotations'][:86] == originals['annotations']
    if name == 'core420':
        assert sha(label_path) == '22e2d196dd5e7008cce2903cbdf831220720b1262d9df1214514c4ff8341a5e7'
        assert sha(CORE210) == 'ff992173ce12d761fc08e872a13d9ac036be939690dcfa97bd571308af93a1b9'
        core210 = read(CORE210)
        for key in ('images', 'annotations'):
            assert labels[key][:210] == core210[key], key
    samples = [i['sample'] for i in labels['images']]
    assert len(set(samples)) == len(samples) == int(name.removeprefix('core'))
    assert samples[:86] == read(OLD / 'complete.json')['membership']
    refs = {side: {r['image']['sample']: r for r in split['modalities']['sonar'][side]}
            for side in ('train', 'val')}
    assert set(samples) <= refs['train'].keys() and set(samples).isdisjoint(refs['val'])
    assert {refs['train'][s]['image']['recording'] for s in samples}.isdisjoint(
        r['image']['recording'] for r in refs['val'].values())
    targets = {a['image_id']: [a['bbox'], a['category_id']] for a in labels['annotations']}
    targets = {i['sample']: targets[i['id']] for i in labels['images']}
    scored = read(GT)
    freeze = {r['image']['id']: r for r in refs['val'].values()}
    assert len(scored['images']) == len(scored['annotations']) == len(freeze) == 725
    for image in scored['images']:
        im = freeze[image['id']]['image']
        for key in ('width', 'height'):
            assert im[key] == image[key]
        assert Path(im['file_name']).name == Path(image['file_name']).name
    for annotation in scored['annotations']:
        old = freeze[annotation['image_id']]['annotation']
        assert [annotation['bbox'], annotation['category_id']] == [old['bbox'], old['category_id']]

    folder = work / name
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f'attempt-{len(list(folder.glob("attempt-*")))+1:02d}'
    out.mkdir()
    train_path = stage(out / 'train-inputs', 'train', samples, refs['train'], targets)
    val_ids = sorted(freeze)
    val_path = stage(work / 'val-inputs', 'val', [freeze[i]['image']['sample'] for i in val_ids], refs['val'])
    cfg = Config.fromfile(str(OLD / 'config.py'), import_custom_modules=False)
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    cfg.train_dataloader.dataset.ann_file = str(train_path)
    for part in (cfg.model.sonar_backbone, cfg.model.sonar_neck):
        part.init_cfg.checkpoint = str(checkpoint)
    iterations = ceil(len(samples) / cfg.train_dataloader.batch_size)
    epochs = ceil(UPDATES / iterations)
    cfg.train_cfg = dict(type='CoreBudgetEpochLoop', max_epochs=epochs, max_updates=UPDATES)
    cfg.max_epochs = epochs
    cfg.work_dir = str(out)
    cfg.default_hooks.checkpoint.interval = epochs
    cfg.default_hooks.logger.interval = 11
    cfg.dump(str(out / 'config.py'))
    audit = VisitAudit(out, targets, expected_initial)
    with trusted_torch_load():
        runner = Runner.from_cfg(cfg)
        runner.register_hook(audit)
        runner.train()
        assert runner.iter == UPDATES and audit.checked == set(samples)
        saved = torch.load(out / f'epoch_{epochs}.pth', map_location='cpu', weights_only=False)
        raw = identified_state(saved, 'raw')
        assert equal_state(raw, runner.model.state_dict())
        torch.save(dict(state_dict=raw), out / 'raw.pth')
        predict(runner.model, cfg, val_path, val_ids, out)
    save(out / 'visited-training.json', dict(audit.seen))
    save(out / 'complete.json', dict(name=name, old_initial=read(OLD/'complete.json')['initial'],
         initial=read(out/'initial.json'), labels_sha256=sha(label_path), split_sha256=sha(SPLIT),
         gt_sha256=sha(GT), input_sha256=sha(train_path), val_input_sha256=sha(val_path),
         config_sha256=sha(out/'config.py'), weight_sha256=sha(out/'raw.pth'),
         predictions_sha256=sha(out/'predictions.json'), seed=0, images=len(samples), updates=runner.iter,
         epochs=epochs, batches_last_epoch=UPDATES-(epochs-1)*iterations, gpu=torch.cuda.get_device_name(),
         torch=torch.__version__, nms_backend=NMS_BACKEND, attempt=out.name))
    release.mkdir(parents=True, exist_ok=False)
    for item in ('config.py','initial.json','complete.json','evaluated-ids.json','predictions.json',
                 'raw.pth','visited-training.json'):
        shutil.copyfile(out / item, release / item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = {'core86': CORE86, 'core210': CORE210, 'core420': CORE420}
    parser.add_argument('name', choices=datasets)
    parser.add_argument('work', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--release', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.name == 'core420':
        default_release = HERE.parent / 'core420/evidence/core420'
        expected_initial = read(HERE / 'evidence/core210/initial.json')
    else:
        default_release = HERE / 'evidence' / args.name
        expected_initial = None
    train(args.work.resolve(), args.checkpoint.resolve(), args.name, datasets[args.name],
          (args.release or default_release).resolve(), expected_initial)


if __name__ == '__main__':
    main()
