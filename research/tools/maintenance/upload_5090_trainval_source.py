"""Upload only the frozen Train/Val provenance and updated runtime to the 5090.

The first deployment copied the materialized Train/Val images and COCOs but not
the frozen release manifest that `verify_trainval` re-hashes.  This script adds
only the non-Test release files plus the runtime change; it never reads the
repository's Test COCO or Test images into the remote training tree.
"""
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'
HOST = '5090-training'
REMOTE = '/root/wzl/recording-repartition-5890'
SOURCE = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition'
FILES = [
    SOURCE / name for name in (
        'build.py', 'stage.py', 'recordings.json', 'reviewed-boxes.json',
        'camera_train_coco.json', 'camera_val_coco.json',
        'sonar_train_coco.json', 'sonar_val_coco.json',
        'train.txt', 'val.txt', 'freeze.json',
    )
] + [ROOT / 'tools/baselines/recording_repartition_runtime.py',
     ROOT / 'tools/baselines/run_recording_repartition_teacher.py']


def main():
    with tempfile.TemporaryDirectory() as temporary:
        package = Path(temporary) / 'recording-repartition-trainval-source.tar'
        with tarfile.open(package, 'w') as archive:
            for file in FILES:
                archive.add(file, arcname=file.relative_to(ROOT).as_posix())
        subprocess.run(
            ['scp', '-F', str(CONFIG), str(package), HOST + ':./' + package.name],
            check=True, timeout=180,
        )
        name = package.name
    script = f"""set -euo pipefail
mkdir -p {REMOTE}/DataSet/paired_scene_coverage_compact/recording-repartition
cd {REMOTE}
tar -xf /mnt/c/Users/Administrator/{name}
rm -- /mnt/c/Users/Administrator/{name}
test -f DataSet/paired_scene_coverage_compact/recording-repartition/freeze.json
test ! -e DataSet/paired_scene_coverage_compact/recording-repartition/camera_test_coco.json
test ! -e DataSet/paired_scene_coverage_compact/recording-repartition/sonar_test_coco.json
echo TRAINVAL_SOURCE_UPLOADED
"""
    import base64
    encoded = base64.b64encode(script.encode()).decode()
    result = subprocess.run(
        ['ssh', '-F', str(CONFIG), HOST,
         f'wsl -d Ubuntu-22.04 -u root -e bash -lc "echo {encoded} | base64 -d | bash -e"'],
        check=True, capture_output=True, timeout=180,
    )
    print(result.stdout.decode('utf-8', 'replace').strip())


if __name__ == '__main__':
    main()
