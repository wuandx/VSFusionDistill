"""Run an individual named arm of the adaptive sonar KD follow-up."""

from argparse import ArgumentParser, Namespace
from math import ceil
from pathlib import Path
import sys

from recording_repartition_runtime import read
from sonar_kd_followup_data import stage


TERMS = {'b': ('bbox', 'obj', 'cls'), 'b-no-box': ('obj', 'cls'), 'b-box': ('bbox',)}


def run(args):
    root = args.root
    protocol = root / 'protocol.md'
    manifest = root / 'freeze.json'
    release = read(manifest)
    counts = {key: release['counts'][key] for key in ('train', 'val')}
    records = {key: release['recordings'][key] for key in counts}
    camera = root / 'camera-teacher'
    common = dict(repo=args.repo, plan=protocol)
    if args.method == 'stage':
        for modality in args.modalities:
            parent = args.camera_parent if modality == 'camera' else args.sonar_parent
            destination = camera / 'data' if modality == 'camera' else root / 'sonar-data'
            stage(destination, manifest, protocol, modality, parent, parent_layout=args.parent_layout)
            if modality == 'sonar' and release['mode'] == 'flyby':
                stage(root / 'holdout-data', manifest, protocol, modality, parent,
                      holdout=True, parent_layout=args.parent_layout)
        return

    sys.path.insert(0, str(args.repo))
    if args.method == 'camera':
        from run_camera_teacher_6_2_2 import run as train

        for phase in ('preflight', 'train'):
            train(Namespace(**common, mode=phase, data=camera / 'data', checkpoint=args.m_init,
                            work_dir=camera / phase), counts=counts, recording_counts=records,
                  name=f"camera-teacher-{release['mode']}-followup")
        return

    from run_sonar_teacher_cmold_2655 import run as train

    seed_root = root / f'seed-{args.seed}'
    folder = root / 't' if args.method == 't' else seed_root / args.method
    folder.mkdir(parents=True, exist_ok=True)
    group = 'b' if args.method in TERMS else 'c' if args.method == 'f' else args.method
    architecture = args.camera_architecture or camera / 'train/resolved_config.py'
    if group == 'c':
        architecture = None
    teacher_sha = (read(root / 't/train/status.json')['raw_sha256'] if group == 'b' or args.method == 'f' else None)
    for phase in ('preflight', 'train'):
        options = Namespace(**common, mode=phase, data=root / 'sonar-data', camera=camera,
                            checkpoint=args.m_init if group == 't' else args.s_init,
                            work_dir=folder / phase, reference=root, seed=args.seed,
                            experiment=None if group == 't' else args.method, group=group, mirror_sonar=group != 't',
                            kd_branch='both', audit_kd_targets=group == 'c',
                            fusion_weights=root / 'fusion-teacher/fusion_teacher.pth' if args.method == 'f' else None,
                            acoustic_rank_teacher=False, camera_multiview=False, teacher_sha=teacher_sha)
        if group == 'b':
            options.response_terms = TERMS[args.method]
        train(options, counts=counts, expected_gpu=args.gpu, camera_architecture=architecture,
              supervised_reference=seed_root / 'a/preflight' if group == 'b' else None)
    finished = read(folder / 'train/status.json')
    assert (finished['status'], finished['completed_epochs'], finished['updates']) == (
        'completed', 50, ceil(counts['train'] / 8) * 50)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('stage', 'camera', 't', 'a', 'c', 'f', *TERMS))
    parser.add_argument('--seed', type=int, choices=(0, 1), default=0)
    parser.add_argument('--gpu', default='NVIDIA GeForce RTX 5090 D v2')
    parser.add_argument('--parent-layout', action='store_true')
    parser.add_argument('--modalities', nargs='+', choices=('camera', 'sonar'), default=['camera', 'sonar'])
    for flag in ('root', 'repo', 'm-init', 's-init', 'camera-architecture', 'camera-parent', 'sonar-parent'):
        parser.add_argument(f'--{flag}', type=lambda s: Path(s).resolve())
    run(parser.parse_args())
