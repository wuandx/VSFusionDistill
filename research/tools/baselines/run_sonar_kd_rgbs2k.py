"""Train one RGBS2K camera-teacher or sonar A/CMOLD arm."""

from argparse import ArgumentParser, Namespace
from math import ceil, isclose
from pathlib import Path
import sys

from prepare_scene_baselines import sha
from recording_repartition_runtime import read


def run(args):
    import run_scene_baseline
    import scene_baseline_runtime

    script_dir = Path(__file__).resolve().parent
    assert all(Path(module.__file__).resolve().parent == script_dir for module in (run_scene_baseline, scene_baseline_runtime))
    root = args.root
    lock = root / 'freeze.json'
    source = read(lock)
    protocol = root / 'protocol.md'
    assert source['protocol_sha256'] == sha(protocol) and not source['official_test_read']
    classes = [row['name'] for row in source['categories']]
    camera = root / 'camera-teacher'
    camera_source = source.get('camera_source_freeze_sha256')
    sonar_input = source.get('sonar_input', 'linear')
    if sonar_input == 'brass':
        reference = root / 'camera-source-freeze.json'
        assert sha(reference) == camera_source and args.method in ('a', 'c')
        original = read(reference)
        for key in ('counts', 'membership', 'categories', 'small_relative_area_by_class'):
            assert source[key] == original[key]
        assert {k: (p['category'], p['camera']) for k, p in source['candidates'].items()} == {
            k: (p['category'], p['camera']) for k, p in original['candidates'].items()}
    common = dict(repo=args.repo, plan=protocol, expand_preflight=True,
                  data_description=f'RGBS2K official Train, fixed single-instance boxes, sonar input {sonar_input}',
                  image_description='native RGB and sonar masks, keep_ratio fixed640 right/bottom pad114 BGR0-255',
                  development_history='category-wise image-ID split within official Train; recording ancestry unavailable')
    sys.path.insert(0, str(args.repo))
    if args.method == 'camera':
        from run_camera_teacher_6_2_2 import run as train

        for phase in ('preflight', 'train'):
            train(Namespace(**common, mode=phase, data=camera / 'data', checkpoint=args.m_init,
                            work_dir=camera / phase), counts=source['counts'], recording_counts=source['recordings'],
                  class_names=classes, expected_gpu=args.gpu, name='rgbs2k-camera-m')
        return

    from run_sonar_teacher_cmold_2655 import run as train

    branch = root / f'seed-{args.seed}' / args.method
    branch.mkdir(parents=True)
    for phase in ('preflight', 'train'):
        options = Namespace(**common, mode=phase, data=root / 'sonar-data', camera=camera, checkpoint=args.s_init,
                            work_dir=branch / phase, reference=root, seed=args.seed, group=args.method,
                            experiment=f'rgbs2k-{args.method}', mirror_sonar=True, camera_multiview=False,
                            kd_branch=args.kd_branch, audit_kd_targets=args.method == 'c', fusion_weights=None,
                            acoustic_rank_teacher=False, teacher_sha=None, num_classes=len(classes))
        architecture = camera / 'train/resolved_config.py' if args.method == 'a' else None
        train(options, counts=source['counts'], expected_gpu=args.gpu, camera_architecture=architecture,
              camera_source_freeze_sha256=camera_source)
        if phase == 'preflight' and args.method == 'c':
            own = read(branch / 'preflight/status.json')['checks']
            baseline = read(branch.parent / 'a/preflight/status.json')['checks']
            assert own['first_epoch_sampler_sha256'] == baseline['first_epoch_sampler_sha256']
            for label in ('full', 'tail'):
                assert own[f'{label}_mirrors'] == baseline[f'{label}_mirrors']
                actual, expected = (state[f'{label}_hard_losses'] for state in (own, baseline))
                assert actual.keys() == expected.keys()
                assert all(isclose(v, expected[k], rel_tol=1e-5, abs_tol=1e-5) for k, v in actual.items())
    final = read(branch / 'train/status.json')
    assert (final['status'], final['updates'], final['completed_epochs']) == (
        'completed', 50 * ceil(source['counts']['train'] / 8), 50)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('camera', 'a', 'c'))
    parser.add_argument('--seed', type=int, choices=(0, 1), default=0)
    parser.add_argument('--kd-branch', choices=('both', 'obj'), default='both')
    parser.add_argument('--gpu', required=True)
    for name in ('root', 'repo', 'm-init', 's-init'):
        parser.add_argument(f'--{name}', type=lambda value: Path(value).resolve(), required=True)
    run(parser.parse_args())
