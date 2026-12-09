"""Wait for the remote B run, then mirror its frozen-raw Val1045 evaluation.

This only runs the pre-registered Val evaluation once B reports ``completed``.
It never reads Test, never copies weights, and never restarts training.  The
remote status is checked over the project-local SSH config; this process is a
transport/evaluation driver, not a training monitor.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'tools/maintenance/ssh-5090.conf'
REMOTE_STATUS = ('/root/wzl/recording-repartition-5890/runs/'
                 'recording-repartition-5890/student-b/train/status.json')
EVAL = ROOT / 'tools/maintenance/evaluate_remote_5090.py'
OUT = ROOT / '.out'
LOG = OUT / 'b-eval-when-done.log'
MARKER = OUT / 'b-val-done.json'
POLL_SECONDS = 120
MAX_SECONDS = 3 * 60 * 60


def ssh_status():
    text = subprocess.check_output(
        ['ssh', '-F', str(CONFIG), '5090-training',
         f'wsl -d Ubuntu-22.04 -u root -e cat {REMOTE_STATUS}'],
        timeout=45,
    ).decode('utf-8')
    return text, json.loads(text)


def write_marker(payload):
    MARKER.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
                      encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with LOG.open('a', encoding='utf-8') as log:
        log.write('waiting for remote B completion\n')
        log.flush()
        while time.monotonic() - started < MAX_SECONDS:
            try:
                text, status = ssh_status()
            except Exception as error:
                log.write(f'status probe failed: {error!r}\n')
                log.flush()
                time.sleep(POLL_SECONDS)
                continue
            state = status.get('status')
            log.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} status={state} '
                      f'raw_sha256={status.get("raw_sha256")}\n')
            log.flush()
            if state == 'completed':
                write_marker(dict(state='completed', raw_sha256=status.get('raw_sha256'),
                                  val_pooled=status.get('val_pooled'),
                                  evaluation='starting'))
                command = [sys.executable, str(EVAL), 'b', '--split', 'val']
                completed = subprocess.run(command, cwd=ROOT, timeout=45 * 60,
                                           capture_output=True, text=True)
                log.write(completed.stdout)
                log.write(completed.stderr)
                log.flush()
                if completed.returncode != 0:
                    write_marker(dict(state='evaluation_failed',
                                      raw_sha256=status.get('raw_sha256'),
                                      returncode=completed.returncode))
                    raise SystemExit(f'evaluation failed: {completed.returncode}')
                write_marker(dict(state='evaluation_completed',
                                  raw_sha256=status.get('raw_sha256'),
                                  val_pooled=status.get('val_pooled'),
                                  output='runs/recording-repartition-5890/evaluation/val-b'))
                return
            if state in ('failed', 'stopped'):
                write_marker(dict(state=state, error=status.get('error')))
                raise SystemExit(f'remote B ended as {state}: {status.get("error")}')
            time.sleep(POLL_SECONDS)
    write_marker(dict(state='timeout'))
    raise SystemExit('timed out waiting for remote B')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'b-eval-when-done-error.log').write_text(traceback.format_exc(),
                                                        encoding='utf-8')
        raise
