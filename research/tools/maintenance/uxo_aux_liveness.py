"""Read OS process liveness alongside the persisted A-pilot state; no torch import."""
from pathlib import Path
import json
import time

ROOT=Path('/root/wzl/uxo-sonar-regime-aux-kd-20261214')
OUT=ROOT/'runs/uxo-sonar-regime-aux-kd'

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None

queues,trainers=[],[]
process_started={}
boot_seconds=float(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
import os
clock_ticks=os.sysconf('SC_CLK_TCK')
for p in Path('/proc').glob('[0-9]*'):
    try:args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
    except OSError:continue
    if any(a.endswith('run_uxo_sonar_regime_aux_kd_queue.py') for a in args):queues.append(int(p.name))
    if any(a.endswith('run_uxo_sonar_regime_aux_kd.py') for a in args):
        trainers.append(int(p.name))
        try:process_started[int(p.name)]=boot_seconds+float((p/'stat').read_text().rsplit(') ',1)[1].split()[19])/clock_ticks
        except (OSError,ValueError,IndexError):pass
state=read(OUT/'queue-state.json') or {}
current=state.get('current')
effective=state.get('status','not_started')
if effective=='running' and not queues:
    effective='orphan_process_running' if trainers else 'stopped_with_stale_state'
progress=read(OUT/current/'progress.json') if current else None
progress_path=OUT/current/'progress.json' if current else None
progress_is_current=bool(progress_path and progress_path.exists() and process_started and progress_path.stat().st_mtime>=min(process_started.values()))
stop=OUT/'queue-stop.txt'
print(json.dumps({'checked_at':time.strftime('%Y-%m-%d %H:%M:%S'),
    'effective_status':effective,'persisted_status':state.get('status'),
    'current':current,'queue_pids':queues,'trainer_and_worker_pids':trainers,
    'progress':progress,'progress_written_by_current_run':progress_is_current,
    'stop_requested':stop.exists() and bool(stop.read_text().strip())},indent=2))
