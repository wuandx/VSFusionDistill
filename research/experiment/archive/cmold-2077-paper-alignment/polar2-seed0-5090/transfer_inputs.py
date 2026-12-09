"""Send only the frozen polar2 training/Val inputs and shared states over the existing LAN hop."""
import argparse
import json
from pathlib import Path
import subprocess
import tarfile

RAW = Path.home() / 'workspace/data/cmold-2077-paper-alignment'
FAN = Path.home() / 'workspace/data/cmold-2077-polar2'
WORK = Path.home() / 'workspace/data/cmold-2077-polar2-transfer'
WIN = 'Administrator@workstation.example.invalid'
SSH_OPTIONS = ['-i', str(Path.home() / '.ssh/id_5090'), '-o', 'IdentitiesOnly=yes',
               '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
               '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4']


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    # Ubuntu 22.04 system Python may be earlier than hashlib.file_digest.
    from hashlib import sha256

    key = sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            key.update(chunk)
    return key.hexdigest()


def package_data(path):
    polar = read(FAN / 'verification.json')
    assert polar['loader_smoke'] == polar['render']['counts'] == {'train': 2077, 'val': 725}
    assert polar['render']['input_sha256'] == sha(RAW / 'inputs.json')
    source = read(RAW / 'inputs.json')
    selected = {
        'inputs/raw-inputs.json': RAW / 'inputs.json',
        'loader-audit.json': RAW / 'loader-audit.json',
        'inputs/polar2-verification.json': FAN / 'verification.json',
        'data/camera-train.json': RAW / 'data/camera-train.json',
        'inputs/raw-seed0-orders.jsonl': RAW / 'a-0/attempt-01/orders.jsonl',
    }
    assert sha(selected['loader-audit.json']) == source['audit_sha256']
    assert sha(selected['data/camera-train.json']) == source['manifest_sha256']['camera']
    for kind, expected in [('finetune','3655648ffc6ed4a9258e008e12f6c15f57ac7790d5cd16fbe03050298efac30e'),
                           ('camera','2e8e4aaa3329f06e821ce8bd29f7f7b92f1007f3e089ff6fc3fa59876a3ebdff')]:
        meta = read(RAW / kind / 'complete.json')
        assert meta['raw_sha256'] == sha(Path(meta['weights'])) == expected
        selected[f'inputs/{kind}.json'] = RAW / kind / 'complete.json'
        selected[f'{kind}/shared/raw.pth'] = Path(meta['weights'])
        selected[f'{kind}/shared/config.py'] = Path(meta['config'])
    for arm in ('a','c'):
        rel = f'seed-0/{arm}/train/resolved_config.py'
        selected[f'source/{rel}'] = RAW / 'source' / rel

    for role, count, prefix in [('train',2077,'data'),('val',725,'source/sonar-data')]:
        manifest = FAN / f'sonar-{role}-dataset.json'
        assert sha(manifest) == polar['conversion'][role]['loader_sha256']
        rows = read(manifest)
        assert len(rows) == count
        assert set(r['sample_id'] for r in rows) == set(source['members' if role == 'train' else 'val'])
        target = 'sonar-train.json' if role == 'train' else 'sonar-val-dataset.json'
        selected[f'{prefix}/{target}'] = manifest
        for variant in ('coco','hashes'):
            name = f'sonar-{role}.{variant}.json' if variant == 'coco' else f'sonar-{role}-hashes.json'
            assert sha(FAN / name) == polar['render']['files'][name]
            selected[f'{prefix}/{name.replace(".coco", "-coco")}'] = FAN / name
        for r in rows:
            rel = Path(r['fp_sonar'])
            assert rel.parts[:2] == ('images',role) and rel.name == r['sample_id'] + '.png'
            selected[f'{prefix}/{rel.as_posix()}'] = FAN / rel
    cameras = read(selected['data/camera-train.json'])
    assert len(cameras) == 2077 and {r['sample_id'] for r in cameras} == set(source['members'])
    for r in cameras:
        rel = Path(r['fp_camera'])
        assert rel.parts[0] == 'camera' and rel.stem == r['sample_id'] and rel.suffix in ('.jpg','.png')
        selected[f'data/{rel.as_posix()}'] = RAW / 'data' / rel
    with tarfile.open(path, 'w') as archive:
        for name, src in selected.items():
            assert src.is_file() and not src.is_symlink()
            archive.add(src,arcname=name,recursive=False)
    print(f'Prepared {len(selected)} files, {path.stat().st_size} bytes',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=('data','code'))
    args=parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    path=WORK / f'cmold-2077-polar2-seed0-{args.kind}.tar'
    if args.kind == 'data' and not path.exists():
        partial=path.with_suffix('.building')
        package_data(partial)
        partial.replace(path)
    if args.kind == 'code':
        here=Path(__file__).resolve().parent
        with tarfile.open(path,'w') as archive:
            for name in ('common.py','objective.py','run.py','verify_loss.py','check_config.py','score.py','env.sh'):
                archive.add(here.parent / name,arcname=name)
            for name in ('protocol.md','prepare_run.py','finalize.py','launch.sh'):
                archive.add(here / name,arcname=name)
            runtime = here.parents[3] / 'tools/baselines'
            for name in ('rank_kd_runtime.py','sonar_2655_combinations_runtime.py',
                         'scene_stratified_camera_runtime.py','scene_baseline_runtime.py',
                         'camera_baseline_runtime.py','prepare_scene_baselines.py'):
                archive.add(runtime / name,arcname=f'runtime/{name}')
    checksum=sha(path)
    print(f'{args.kind} archive SHA-256 {checksum}',flush=True)
    target=f'./{path.name}'
    cmds=f'put {path} {target}\n'.encode()
    subprocess.run(['sftp','-q','-b','-',*SSH_OPTIONS,WIN],input=cmds,check=True)
    print(f'Uploaded {args.kind} archive SHA-256 {checksum}',flush=True)


if __name__=='__main__':
    main()
