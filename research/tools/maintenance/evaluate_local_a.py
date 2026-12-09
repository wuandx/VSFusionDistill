"""Wait for the local A run, then evaluate its frozen epoch-50 raw on Val1045.

This driver deliberately lives outside ``tools/baselines`` so the remote B
preflight/train source digest is unchanged.  It never touches Test.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/recording-repartition-5890'
TRAIN = RUN / 'student-a/train'
DATA = RUN / 'data'
OUT = RUN / 'evaluation/val-a'
LOG = ROOT / '.out/evaluate-local-a.log'
PYTHON = '/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python'
REPO = Path(r'D:\agent_workspace\水下\声呐目标检测\code\VSFusionDistill')


def wsl_path(path):
    path = Path(path).resolve()
    return '/mnt/' + path.drive.rstrip(':').lower() + path.as_posix()[2:]


def status():
    return json.loads((TRAIN / 'status.json').read_text(encoding='utf-8'))


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 3600
    while time.time() < deadline:
        current = status()
        if current.get('status') == 'completed':
            break
        if current.get('status') in {'failed', 'stopped'}:
            raise SystemExit(f'A stopped before evaluation: {current.get("error")}')
        time.sleep(45)
    else:
        raise SystemExit('timed out waiting for A completion')
    assert status()['test_content_read'] is False
    if OUT.exists():
        print(f'{OUT} already exists; refusing to overwrite')
        return
    command = [
        'wsl', '-d', 'Ubuntu-22.04', '-u', 'root', '-e',
        'env', 'PYTHONDONTWRITEBYTECODE=1', PYTHON,
        wsl_path(ROOT / 'tools/baselines/evaluate_recording_repartition.py'),
        'a', '--split', 'val',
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
    metrics = json.loads((OUT / 'metrics.json').read_text(encoding='utf-8'))
    print(json.dumps({'state': 'completed', 'output': str(OUT), 'pooled': metrics['pooled']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
