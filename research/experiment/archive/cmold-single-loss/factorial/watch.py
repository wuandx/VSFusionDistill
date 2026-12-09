"""Monitor this specific 5090 run and collect every new group of accepted endpoints."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from manage import HERE, TASK, powershell


def run(command):
    return subprocess.run(command,cwd=HERE,text=True,capture_output=True,timeout=2700,check=True)


def event(message):
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'),message,flush=True)


if __name__ == '__main__':
    last_collected=-1
    last_activity=None
    errors=0
    while True:
        try:
            state=json.loads(run([sys.executable,'-B','manage.py','status']).stdout)
            accepted=len(state['complete'])
            if accepted>max(last_collected,0):
                log=run(['uv','run','--isolated','--with','pycocotools==2.0.11','python','-B','collect.py'])
                event(log.stdout.strip())
            last_collected=accepted
            if state['failures']:
                raise SystemExit(f"Remote arm failures: {state['failures']}")
            if accepted==16:
                results=json.loads((HERE/'results.json').read_bytes())
                assert results['accepted']==16 and set(results['comparisons_pp'])=={'0','1'}
                event('All sixteen arms finished and both seed contrasts verified')
                break
            phase=tuple((n,int(p['complete_epochs'])//25) for n,p in state.get('progress',{}).items())
            if phase!=last_activity:
                event(f'accepted={accepted} completed 25-epoch intervals={phase}')
                last_activity=phase
            if time.time()-state.get('unix',time.time())>180:
                live=powershell(f"(Get-ScheduledTask -TaskName '{TASK}').State")
                if live.strip()!='Running':
                    event('Queue heartbeat is stale and Windows task has stopped; resubmitting')
                    run([sys.executable,'-B','manage.py','start'])
            errors=0
        except (subprocess.SubprocessError,KeyError,ValueError,OSError) as exc:
            errors+=1
            event(f'Attempt {errors} failed: {exc!r}')
            if errors>=5:
                raise
        time.sleep(45)
