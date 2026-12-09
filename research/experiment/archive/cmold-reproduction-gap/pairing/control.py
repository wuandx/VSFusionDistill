"""Run matched true/shuffled teacher controls after the predeclared trigger."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from replay import HERE, WORK, donors, read, sha

sys.path.insert(0, str(HERE.parent / 'representation'))
import train_representation as matched
from collect_training import KEYS

EXPERIMENT = Path.home() / 'workspace/data/cmold-gap-within-class-384'
INPUTS = HERE.parent / 'representation/training-results.json'
PROTOCOL = HERE / 'deterministic-amendment.md'


def plan():
    contrasts = read(INPUTS)['contrasts_pp']
    eligible = [mode for mode in ('fan', 'raw')
                if all(contrasts[f'{mode}-{seed}']['mAP'] > 0 for seed in (0, 1))]
    mode = eligible[0] if eligible else None
    decision = dict(eligible=eligible, selected=mode, source_sha256=sha(INPUTS),
                    protocol_sha256=sha(HERE / 'protocol.md'), amendment_sha256=sha(PROTOCOL))
    if mode:
        original = read(WORK / 'camera/camera-train-dataset.json')
        by_id = {row['sample_id']: row for row in original}
        mapping, _ = donors(read(WORK / 'raw/sonar-train-dataset.json'))
        assert set(by_id) == set(mapping) == set(mapping.values())
        EXPERIMENT.mkdir(parents=True, exist_ok=True)
        for variant in ('true', 'same', 'repeat'):
            folder = EXPERIMENT / variant
            folder.mkdir()
            for geometry in ('raw', 'fan'):
                (folder / geometry).symlink_to(WORK / geometry, target_is_directory=True)
            camera = folder / 'camera'
            freeze = read(WORK / 'freeze.json')
            if variant == 'same':
                (camera / 'images').mkdir(parents=True)
                shuffled = []
                for row in original:
                    receiver = row['sample_id']
                    giver = mapping[receiver]
                    source = deepcopy(by_id[giver])
                    assert row['labels_camera'] == source['labels_camera'] and row['recording'] != source['recording']
                    image = source['fp_camera']
                    os.link(WORK / 'camera' / image, camera / image)
                    source.update(sample_id=receiver, optical_source_sample_id=giver)
                    shuffled.append(source)
                annotation = camera / 'camera-train-dataset.json'
                matched.save(annotation, shuffled)
                freeze['sha256']['camera/camera-train-dataset.json'] = sha(annotation)
                freeze['donors'] = mapping
            else:
                camera.symlink_to(WORK / 'camera', target_is_directory=True)
            freeze.update(protocol_sha256=sha(PROTOCOL), original_protocol_sha256=sha(HERE / 'protocol.md'),
                          parent_freeze_sha256=sha(WORK / 'freeze.json'), variant=variant)
            matched.save(folder / 'freeze.json', freeze)
    matched.save(HERE / 'decision.json', decision)


def strict():
    torch = matched.torch
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'


class StrictAudit(matched.Audit):
    def before_train_iter(self, runner, batch_idx, data_batch=None):
        if runner.iter == 0:
            strict()
        super().before_train_iter(runner, batch_idx, data_batch)


def variant_run(variant, seed):
    torch = matched.torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    strict()
    matched.Audit = StrictAudit
    matched.WORK = EXPERIMENT / variant
    matched.PROTOCOL = PROTOCOL
    mode = read(HERE / 'decision.json')['selected']
    matched.train(mode, 'c', seed)
    strict()
    out = matched.WORK / f'{mode}-c-{seed}'
    state = matched.identified_state(torch.load(out / 'epoch_50.pth', map_location='cpu', weights_only=False), 'raw')
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    matched.save(out / 'strict.json', dict(canonical_weight_sha256=digest.hexdigest(), tensors=len(state),
                 script_sha256=sha(Path(__file__)), strict=True, workspace=os.environ['CUBLAS_WORKSPACE_CONFIG']))


def run(seed):
    mode = read(HERE / 'decision.json')['selected']
    if mode is None:
        return
    variants = ['true', 'same', 'repeat'] if seed == 0 else ['true', 'same']
    for variant in variants:
        end = EXPERIMENT / variant / f'{mode}-c-{seed}' / 'strict.json'
        if end.exists():
            continue
        with (EXPERIMENT / f'{variant}-{seed}.log').open('a') as log:
            subprocess.run([sys.executable, '-B', '-u', __file__, 'variant', '--variant', variant,
                            '--seed', str(seed)], stdout=log, stderr=subprocess.STDOUT, check=True)


def collect():
    decision = read(HERE / 'decision.json')
    mode = decision['selected']
    if mode is None:
        matched.save(HERE / 'control-results.json', dict(decision=decision, trained_arms=0))
        return
    source = read(INPUTS)['arms']
    result, differences, files = {}, {}, []
    for variant in ('true', 'same', 'repeat'):
        folder = EXPERIMENT / variant
        files += [folder / 'freeze.json']
        if variant == 'same':
            files += [folder / 'camera/camera-train-dataset.json']
        for seed in ((0,) if variant == 'repeat' else (0, 1)):
            name = f'{mode}-c-{seed}'
            out = folder / name
            reference = source[name]
            endpoint = read(out / 'complete.json')
            assert endpoint['updates'] == 2400 and endpoint['teacher_sha256'] == reference['teacher_sha256']
            assert endpoint['order_sha256'] == reference['order_sha256'] == sha(out / 'orders.txt')
            assert read(out / 'initial.json')['sha256'] == reference['initial_student_sha256']
            metrics = out / 'monitor_val_actual_raw_epoch050'
            predictions = metrics / 'predictions.json'
            assert endpoint['predictions_sha256'] == sha(predictions)
            with redirect_stdout(StringIO()):
                gt = COCO(str(WORK / mode / 'sonar-val-coco.json'))
                ev = COCOeval(gt, gt.loadRes(read(predictions)), 'bbox')
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            pooled = dict(zip(KEYS, map(float, ev.stats), strict=True))
            assert max(abs(endpoint['pooled'][key] - val) for key, val in pooled.items()) < 1e-9
            result[f'{variant}-{seed}'] = dict(pooled=pooled, strict=read(out / 'strict.json'),
                                               predictions_sha256=sha(predictions))
            files += [out / f for f in ('complete.json', 'strict.json', 'orders.txt', 'initial.json', 'resolved_config.py')]
            files += [predictions, metrics / 'metrics.json']
    repeat = {k: result['true-0'][k] == result['repeat-0'][k] for k in ('strict', 'predictions_sha256')}
    for seed in (0, 1):
        differences[seed] = {key: 100 * (result[f'true-{seed}']['pooled'][key] -
                                         result[f'same-{seed}']['pooled'][key]) for key in KEYS}
    archive = HERE / 'control-evidence.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(EXPERIMENT))
    matched.save(HERE / 'control-results.json', dict(decision=decision, trained_arms=5, arms=result,
                 true_minus_same_pp=differences, repeat_checks=repeat, archive_sha256=sha(archive)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['plan', 'collect', 'train', 'variant'])
    p.add_argument('--seed', type=int, choices=[0, 1])
    p.add_argument('--variant', choices=['true', 'same', 'repeat'])
    args = p.parse_args()
    if args.command == 'plan':
        plan()
    elif args.command == 'train':
        run(args.seed)
    elif args.command == 'variant':
        variant_run(args.variant, args.seed)
    else:
        collect()
