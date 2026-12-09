"""Evaluate A's frozen epoch-50 raw on Test973 after both A and B are complete.

This is deliberately outside ``tools/baselines`` so the remote B source digest is
untouched.  It only runs after the separately gated Test synchronization has
materialized the copy and mirrored the completed B status locally.
"""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/recording-repartition-5890'
TRAIN = RUN / 'student-a/train'
DATA = RUN / 'data'
OUT = RUN / 'evaluation/test-a'
LOG = ROOT / '.out/evaluate-local-test-a.log'
PYTHON = '/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python'
REPO = Path(r'D:\\agent_workspace\\水下\\声呐目标检测\\code\\VSFusionDistill')


def wsl_path(path):
    path = Path(path).resolve()
    return '/mnt/' + path.drive.rstrip(':').lower() + path.as_posix()[2:]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    a = read(TRAIN / 'status.json')
    b = read(RUN / 'student-b/train/status.json')
    for group, status in (('a', a), ('b', b)):
        assert status['status'] == 'completed', f'{group} not completed'
        assert status['test_content_read'] is False, f'{group} already read Test'
        assert status['raw_sha256'] and status['val_pooled'], f'{group} lacks frozen evidence'
    assert (RUN / 'student-b/train/status-mirror.json').is_file(), (
        'local B status is not a verified remote mirror'
    )
    freeze = read(DATA / 'test-freeze.json')
    assert freeze['test_content_read'] is True
    assert freeze['counts']['test'] == 973
    assert (DATA / 'sonar-test-dataset.json').is_file()
    if OUT.exists():
        raise SystemExit(f'{OUT} already exists; refusing to overwrite')
    LOG.parent.mkdir(parents=True, exist_ok=True)
    command = [
        'wsl', '-d', 'Ubuntu-22.04', '-u', 'root', '-e',
        'env', 'PYTHONDONTWRITEBYTECODE=1', PYTHON,
        wsl_path(ROOT / 'tools/baselines/evaluate_recording_repartition.py'),
        'a', '--split', 'test',
        '--train', wsl_path(TRAIN),
        '--data', wsl_path(DATA),
        '--repo', wsl_path(REPO),
        '--output', wsl_path(OUT),
    ]
    with LOG.open('w', encoding='utf-8') as handle:
        handle.write(' '.join(command) + '\n')
        handle.flush()
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, text=True)
        handle.write(f'\nexit={result.returncode}\n')
    if result.returncode:
        raise SystemExit(result.returncode)
    metrics = read(OUT / 'metrics.json')
    assert metrics['counts']['images'] == metrics['counts']['gt'] == 973
    print(json.dumps({'state': 'completed', 'output': str(OUT),
                      'pooled': metrics['pooled']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
