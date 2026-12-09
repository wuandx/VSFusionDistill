"""Watch local A and 5090 teacher/B via the dashboard API; no writes to runs."""
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = 'http://127.0.0.1:8770/api/overview'
ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / '.out/watch-recording-repartition.json'
TERMINAL = {'completed', 'failed', 'error'}
IDS = ('recording_a', 'recording_teacher', 'recording_b')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read():
    with urllib.request.urlopen(API, timeout=45) as response:
        data = json.load(response)
    by_id = {row['id']: row for row in data['current'] if row.get('id') in IDS}
    result = {}
    for name in IDS:
        row = by_id.get(name)
        if not row:
            result[name] = dict(state='missing', progress=None, error=None)
            continue
        progress = row.get('progress') or {}
        result[name] = dict(state=row.get('state'), declared_status=row.get('declared_status'),
                            error=row.get('error'), current=progress.get('current'),
                            total=progress.get('total'), eta_seconds=progress.get('eta_seconds'),
                            val_mAP=(row.get('latest_val') or {}).get('metrics', {}).get('pooled', {}).get('mAP'))
    return result


def main():
    previous = {}
    deadline = time.time() + 4 * 3600
    terminal_seen = {name: False for name in IDS}
    while time.time() < deadline:
        try:
            rows = read()
        except Exception as exc:  # dashboard restart, transient network or remote timeout
            print(f'{now()} API error: {exc!r}', flush=True)
            time.sleep(60)
            continue
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(dict(updated_at=now(), rows=rows), indent=2) + '\n')
        for name, row in rows.items():
            signature = (row.get('state'), row.get('current'), row.get('error'))
            if signature != previous.get(name):
                print(f'{now()} {name}: {json.dumps(row, ensure_ascii=False)}', flush=True)
                previous[name] = signature
            if row.get('state') in TERMINAL:
                terminal_seen[name] = True
        if terminal_seen['recording_a'] and terminal_seen['recording_b']:
            print(f'{now()} A and B reached terminal states', flush=True)
            return 0
        if rows['recording_teacher'].get('state') == 'failed':
            print(f'{now()} teacher failed; B cannot start', flush=True)
            return 1
        time.sleep(60)
    print(f'{now()} watcher timed out', flush=True)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
