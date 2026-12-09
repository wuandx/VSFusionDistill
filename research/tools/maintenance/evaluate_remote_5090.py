"""Evaluate frozen epoch-50 B/teacher on the 5090 and mirror artifacts.

Val evaluation can run immediately after training.  Test evaluation is only
allowed after the separately gated Test synchronization, which verifies both
completed A/B statuses, test-content provenance, and uploads only the frozen
Test files.  The remote training entry is never modified.
"""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REMOTE = '/root/wzl/recording-repartition-5890'
REMOTE_RUN = f'{REMOTE}/runs/recording-repartition-5890'
REMOTE_REPO = '/root/wzl/compact_camera_m_teacher/source'
PYTHON = '/root/pby/code/VSFusionDistill/.venv-gpu/bin/python'
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'
HOST = '5090-training'
LOCAL = ROOT / 'runs/recording-repartition-5890/evaluation'


def ssh(command, timeout=1800):
    return subprocess.check_output(
        ['ssh', '-F', str(CONFIG), HOST, command], timeout=timeout
    ).decode('utf-8', 'replace')


def bash(script, timeout=1800):
    encoded = base64.b64encode(script.encode()).decode()
    return ssh(f'wsl -d Ubuntu-22.04 -u root -e bash -lc '
               f'"echo {encoded} | base64 -d | bash -e"', timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=('b', 'teacher'))
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    args = parser.parse_args()
    train = f'{REMOTE_RUN}/student-b/train' if args.group == 'b' else f'{REMOTE_RUN}/camera-teacher/train'
    output = f'{REMOTE_RUN}/evaluation/{args.split}-{args.group}'
    status_text = ssh(f'wsl -d Ubuntu-22.04 -u root -e cat {train}/status.json')
    status = json.loads(status_text)
    assert status['status'] == 'completed', status['status']
    assert status['test_content_read'] is False
    assert status['raw_sha256']
    local_out = LOCAL / f'{args.split}-{args.group}'
    if local_out.exists():
        raise SystemExit(f'{local_out} already exists; refusing to overwrite')
    remote_state = bash(f"""set -euo pipefail
if [ -e {output} ]; then echo PRESENT; else echo ABSENT; fi
""").strip()
    if remote_state == 'PRESENT':
        raise SystemExit(f'{output} already exists on the 5090; refusing to overwrite')
    if args.split == 'test':
        bash(f"""set -euo pipefail
cd {REMOTE}/tools/baselines
{PYTHON} - <<'PY'
from recording_repartition_runtime import verify_test
print(verify_test('{REMOTE_RUN}/data'))
PY
""")
    script = f"""set -euo pipefail
mkdir -p {REMOTE_RUN}/evaluation
cd {REMOTE}/tools/baselines
{PYTHON} evaluate_recording_repartition.py {args.group} --split {args.split} \\
  --train {train} \\
  --data {REMOTE_RUN}/data \\
  --repo {REMOTE_REPO} \\
  --output {output} \\
  > {output}.log 2>&1
tar -czf /mnt/c/Users/Administrator/recording-repartition-{args.split}-{args.group}.tar.gz \\
  -C {REMOTE_RUN}/evaluation {args.split}-{args.group}
"""
    bash(script)
    with tempfile.TemporaryDirectory() as temporary:
        package = Path(temporary) / f'recording-repartition-{args.split}-{args.group}.tar.gz'
        subprocess.run(
            ['scp', '-F', str(CONFIG), f'{HOST}:./{package.name}', str(package)],
            check=True, timeout=900,
        )
        LOCAL.mkdir(parents=True, exist_ok=True)
        with tarfile.open(package, 'r:gz') as archive:
            # The archive contains only the evaluation directory named below.
            for member in archive.getmembers():
                if member.name != f'{args.split}-{args.group}' and not member.name.startswith(f'{args.split}-{args.group}/'):
                    raise SystemExit(f'unexpected archive member: {member.name}')
            archive.extractall(LOCAL)
    metrics = json.loads((local_out / 'metrics.json').read_text(encoding='utf-8'))
    print(json.dumps({'group': args.group, 'split': args.split, 'output': str(local_out), 'pooled': metrics['pooled']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
