"""Stage and execute the external RGBS2K A/CMOLD comparison."""

from argparse import ArgumentParser
from hashlib import md5
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import urllib.request

from deploy_sonar_kd_followup import AB, ENV, LIB, LIBRARY, REMOTE_M, REMOTE_TASK, REPO, ROOT, RUN, S_CHECKPOINT, TC
from deploy_sonar_kd_followup import bash, dump, install, powershell, read_remote, sha


LOCAL_ROOT = RUN / 'rgbs2k'
LINEAR_REMOTE = '/root/wzl/sonar-ap50-rgbs2k'
REMOTE = LINEAR_REMOTE
TASK = 'UXOSonarAP50RGBS2K'
PROTOCOL = ROOT / 'experiment/plans/sonar-kd-rgbs2k-transfer.md'
SCRIPTS = ('run_sonar_kd_rgbs2k.py', 'run_sonar_teacher_cmold_2655.py', 'run_camera_teacher_6_2_2.py',
           'run_scene_baseline.py', 'scene_baseline_runtime.py', 'sonar_2655_combinations_runtime.py')
SCORERS = ('score_sonar_kd_rgbs2k.py', 'diagnose_sonar_kd_teacher_availability.py',
           'evaluate_sonar_recording_holdout.py', 'score_sonar_kd_development.py')


def launcher(method):
    return f'''#!/bin/bash
set -Eeuo pipefail
cd {REMOTE}
exec > {method}.log 2>&1
export PYTHONPATH="$PWD/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir {method}-tmp
export TMPDIR="$PWD/{method}-tmp"
worker=(/usr/bin/python3 -B -u scripts/run_sonar_kd_rgbs2k.py)
common=(--root "$PWD" --repo {REPO} --m-init {REMOTE_M} --s-init {S_CHECKPOINT} --gpu 'NVIDIA GeForce RTX 5090 D v2')
'''


def stage():
    manifest = json.loads((LOCAL_ROOT / 'freeze.json').read_bytes())
    assert manifest['protocol_sha256'] == sha(PROTOCOL) and manifest['counts'] == {'train': 856, 'val': 210}
    assert not (LOCAL_ROOT / 'deployment.json').exists()
    brass = manifest.get('sonar_input') == 'brass'
    shutil.copyfile(PROTOCOL, LOCAL_ROOT / 'protocol.md')
    with TemporaryDirectory() as temporary:
        run = Path(temporary) / 'camera.sh'
        run.write_text(launcher('camera') + '''exec "${worker[@]}" camera "${common[@]}"
''', encoding='utf-8', newline='\n')
        payload = {f'scripts/{name}': LIBRARY / name for name in SCRIPTS}
        payload.update({'freeze.json': LOCAL_ROOT / 'freeze.json', 'protocol.md': LOCAL_ROOT / 'protocol.md',
                        'sonar-data': LOCAL_ROOT / 'sonar-data'})
        data_folders = ['sonar-data']
        if brass:
            bridge = f'''test "$(sha256sum {LINEAR_REMOTE}/freeze.json | cut -d ' ' -f1)" = {manifest['camera_source_freeze_sha256']}
test -f {LINEAR_REMOTE}/camera-teacher/train/raw_epoch_50.pth
ln -s {LINEAR_REMOTE}/freeze.json camera-source-freeze.json
ln -s {LINEAR_REMOTE}/camera-teacher camera-teacher
'''
        else:
            payload.update({'camera.sh': run, 'camera-teacher/data': LOCAL_ROOT / 'camera-teacher/data'})
            data_folders.append('camera-teacher/data')
            bridge = 'bash -n camera.sh'
        manifests = {f'{path}/dataset-freeze.json': sha(LOCAL_ROOT / path / 'dataset-freeze.json')
                     for path in data_folders}
        hashes = {name: sha(path) for name, path in payload.items() if path.is_file()} | manifests
        checks = '\n'.join(f'test "$(sha256sum {name} | cut -d \' \' -f1)" = {hash}' for name, hash in hashes.items())
        install(payload, f'''mkdir {REMOTE}
tar --no-same-owner -m -xf "$incoming" -C {REMOTE}
cd {REMOTE}
{checks}
{bridge}
''', transfer_timeout=7200)
    dump(LOCAL_ROOT / 'deployment.json', dict(remote=REMOTE, hashes=hashes, counts=manifest['counts'],
         camera_source_freeze_sha256=manifest.get('camera_source_freeze_sha256')))


def launch(script, suffix):
    command = f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$prior = Get-ScheduledTask -TaskName '{REMOTE_TASK}'
$action = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE}/{script}'
Register-ScheduledTask -TaskName '{TASK}{suffix}' -Principal $prior.Principal -Action $action -Settings (New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 2)) | Out-Null
Start-ScheduledTask -TaskName '{TASK}{suffix}'
(Get-ScheduledTask -TaskName '{TASK}{suffix}').State
'''
    print(powershell(command).strip())


def camera():
    assert REMOTE == LINEAR_REMOTE
    assert (LOCAL_ROOT / 'deployment.json').is_file()
    bash(f'''cd {REMOTE}
test ! -e camera-teacher/preflight
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 12000 )); then echo "Camera preflight requires a free slot; currently $free MiB."; exit 1; fi
''')
    launch('camera.sh', 'Camera')


def baselines():
    assert (LOCAL_ROOT / 'deployment.json').is_file()
    bash(f'''cd {REMOTE}
test -f camera-teacher/train/resolved_config.py
test ! -e seed-0
test ! -e seed-1
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
test "$free" -ge 11000
''')
    with TemporaryDirectory() as temporary:
        run = Path(temporary) / 'baselines.sh'
        run.write_text(launcher('baselines') + '''"${worker[@]}" a "${common[@]}" --seed 0 > a-seed-0.log 2>&1 & a=$!
"${worker[@]}" a "${common[@]}" --seed 1 > a-seed-1.log 2>&1 & b=$!
wait "$a"
wait "$b"
echo baselines-completed
''', encoding='utf-8', newline='\n')
        install({'baselines.sh': run}, f'''cd {REMOTE}
test ! -e baselines.sh
tar --no-same-owner -m -xf "$incoming"
bash -n baselines.sh
''')
        dump(LOCAL_ROOT / 'early-baselines.json', dict(runner_sha256=sha(run), device='5090'))
    launch('baselines.sh', 'Baselines')


def students(branch):
    assert (LOCAL_ROOT / 'deployment.json').is_file()
    selection = LOCAL_ROOT / 'student-selection.json'
    assert not selection.exists()
    proof = json.loads(bash(f'''cd {REMOTE}
if [[ -e baselines.sh ]]; then
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  test "$free" -ge 8000
else
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
fi
/usr/bin/python3 -B - <<'PY'
from pathlib import Path
import json
s=json.load(open('camera-teacher/train/status.json'))
assert (s['status'],s['completed_epochs'],s['updates']) == ('completed',50,5350)
source=json.load(open('freeze.json'))
if 'camera_source_freeze_sha256' in source:
    assert s['identity']['source_freeze_sha256'] == source['camera_source_freeze_sha256']
early_baselines = Path('baselines.sh').exists()
if early_baselines:
    for seed in (0, 1):
        preflight = json.load(open(f'seed-{{seed}}/a/preflight/status.json'))
        assert preflight['status'] == 'preflight_passed' and preflight['seed'] == seed
print(json.dumps(dict(teacher_sha256=s['raw_sha256'], val=s['val']['50'], early_baselines=early_baselines)))
PY
'''))
    dump(selection, dict(kd_branch=branch, **proof))
    with TemporaryDirectory() as temporary:
        run = Path(temporary) / 'students.sh'
        run.write_text(launcher('students') + f'''run_arm() {{
  local method=$1 seed=$2
  "${{worker[@]}}" "$method" "${{common[@]}}" --seed "$seed" --kd-branch {branch} > "$method-seed-$seed.log" 2>&1
}}
if [[ -e baselines.sh ]]; then
  run_arm c 0 & c0=$!
  /usr/bin/python3 -B - <<'PY'
import json
from pathlib import Path
from time import monotonic, sleep
deadline = monotonic() + 7200
while monotonic() < deadline:
    try:
        states = [json.loads(Path(f'seed-{{seed}}/a/train/status.json').read_bytes()) for seed in (0, 1)]
    except json.JSONDecodeError:
        sleep(10)
        continue
    for seed, state in enumerate(states):
        assert state['seed'] == seed and state['status'] in ('preparing', 'training', 'completed'), state
    if all((state['status'], state['completed_epochs'], state['updates']) == ('completed', 50, 5350) for state in states):
        break
    sleep(10)
else:
    raise SystemExit('Earlier RGBS2K baselines did not complete within two hours.')
PY
  run_arm c 1 & c1=$!
  wait "$c0"
  wait "$c1"
else
  for method in a c; do
    run_arm "$method" 0 & a=$!
    run_arm "$method" 1 & b=$!
    wait "$a"
    wait "$b"
  done
fi
/usr/bin/python3 -B -u scoring/score_sonar_kd_rgbs2k.py lock --root "$PWD" --output weights-freeze.json
/usr/bin/python3 -B -u scoring/score_sonar_kd_rgbs2k.py development --root "$PWD" --weight-lock weights-freeze.json --output development-summary.json
echo students-completed
''', encoding='utf-8', newline='\n')
        payload = {'students.sh': run, 'student-selection.json': selection}
        payload.update({f'scoring/{name}': ROOT / 'tools/analysis' / name for name in SCORERS})
        payload.update({f'scoring/{name}': LIBRARY / name for name in ('recording_holdout_110049.py', 'evaluate_sonar_test885.py')})
        install(payload, f'''cd {REMOTE}
test ! -e students.sh
tar --no-same-owner -m -xf "$incoming"
bash -n students.sh
''')
    launch('students.sh', 'Students')


def collect_development():
    names = ('weights-freeze.json', 'development-summary.json', 'camera-teacher/train/status.json')
    for seed in (0, 1):
        for method in ('a', 'c'):
            arm = f'seed-{seed}/{method}'
            key = f'{arm}/train'
            names += (f'{arm}/preflight/status.json',)
            names += tuple(f'{key}/{item}' for item in ('status.json', 'inputs.json', 'resolved_config.py',
                      'monitor_val_actual_raw_epoch050/predictions.json', 'monitor_val_actual_raw_epoch050/metrics.json'))
            if method == 'c':
                names += tuple(f'{key}/actual-kd-targets-{epoch:02d}.json' for epoch in (1, 50))
    for i in range(0, len(names), 6):
        for name, content in read_remote(REMOTE, names[i:i+6]).items():
            output = LOCAL_ROOT / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(content)
    locked = json.loads((LOCAL_ROOT / 'weights-freeze.json').read_bytes())
    assert locked['source_freeze_sha256'] == sha(LOCAL_ROOT / 'freeze.json')
    assert locked['protocol_sha256'] == sha(LOCAL_ROOT / 'protocol.md')


def test():
    assert (LOCAL_ROOT / 'weights-freeze.json').is_file() and (LOCAL_ROOT / 'development-summary.json').is_file()
    locked = json.loads((LOCAL_ROOT / 'weights-freeze.json').read_bytes())
    assert locked['protocol_sha256'] == sha(LOCAL_ROOT / 'protocol.md')
    source = ROOT / 'DataSet/sources/rgbs2k'
    test_list = source / 'test.txt'
    if not test_list.exists():
        with urllib.request.urlopen('https://zenodo.org/api/records/19114162', timeout=20) as response:
            record = json.load(response)
        entry = next(row for row in record['files'] if row['key'] == 'test.txt')
        with urllib.request.urlopen(entry['links']['self'], timeout=20) as response:
            raw = response.read()
        assert md5(raw).hexdigest() == '6169402603eaa18b9b3a4563e2282d93'
        test_list.write_bytes(raw)
    output = LOCAL_ROOT / 'official-test'
    if not (output / 'freeze.json').is_file():
        sonar_input = json.loads((LOCAL_ROOT / 'freeze.json').read_bytes()).get('sonar_input', 'linear')
        subprocess.run([sys.executable, '-B', str(LIBRARY / 'prepare_rgbs2k_detection.py'),
                        '--archive', str(source / 'RGBS2K.zip'), '--train-list', str(test_list),
                        '--output', str(output), '--protocol', str(LOCAL_ROOT / 'protocol.md'),
                        '--train-freeze', str(LOCAL_ROOT / 'freeze.json'),
                        '--weight-lock', str(LOCAL_ROOT / 'weights-freeze.json'), '--sonar-input', sonar_input], check=True)
    with TemporaryDirectory() as temporary:
        run = Path(temporary) / 'external-test.sh'
        run.write_text(launcher('official-test') + f'''test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
/usr/bin/python3 -B -u scoring/score_sonar_kd_rgbs2k.py holdout --root "$PWD" --weight-lock weights-freeze.json \\
 --holdout "$PWD/official-test" --output test-scored --repo {REPO}
''', encoding='utf-8', newline='\n')
        payload = {'external-test.sh': run, 'official-test/freeze.json': output / 'freeze.json',
                   'official-test/sonar-holdout-data': output / 'sonar-holdout-data'}
        install(payload, f'''cd {REMOTE}
test ! -e official-test
tar --no-same-owner -m -xf "$incoming"
test "$(sha256sum official-test/freeze.json | cut -d ' ' -f1)" = {sha(output / 'freeze.json')}
test "$(sha256sum weights-freeze.json | cut -d ' ' -f1)" = {sha(LOCAL_ROOT / 'weights-freeze.json')}
bash -n external-test.sh
''', transfer_timeout=3600)
    launch('external-test.sh', 'Test')


def collect_test():
    names = ['test-scored/summary.json']
    for seed in (0, 1):
        for method in ('a', 'c'):
            names.extend(f'test-scored/seed-{seed}/{method}/{name}' for name in ('predictions.json', 'metrics.json', 'summary.json'))
    for i in range(0, len(names), 6):
        for name, content in read_remote(REMOTE, tuple(names[i:i+6])).items():
            path = LOCAL_ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


def status():
    print(bash(f'''cd {REMOTE}
/usr/bin/python3 -B - <<'PY'
import json
from pathlib import Path
rows = {{}}
for folder in ('camera-teacher', 'seed-0/a', 'seed-0/c', 'seed-1/a', 'seed-1/c'):
    for phase in ('train', 'preflight'):
        p = Path(folder) / phase / 'status.json'
        if p.is_file():
            values = json.loads(p.read_bytes())
            rows[folder] = {{k: values[k] for k in ('status','completed_epochs','updates','error') if k in values}}
            break
rows['weights_locked'] = Path('weights-freeze.json').is_file()
rows['development_scored'] = Path('development-summary.json').is_file()
rows['official_test_scored'] = Path('test-scored/summary.json').is_file()
print(json.dumps(rows, indent=2))
PY
''').strip())


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'camera', 'baselines', 'students', 'status', 'collect-development', 'test', 'collect-test'))
    parser.add_argument('--kd-branch', choices=('both', 'obj'), default='both')
    parser.add_argument('--sonar-input', choices=('linear', 'brass'), default='linear')
    args = parser.parse_args()
    if args.sonar_input == 'brass':
        LOCAL_ROOT = RUN / 'rgbs2k-brass'
        REMOTE = f'{LINEAR_REMOTE}-brass'
        TASK += 'Brass'
        PROTOCOL = ROOT / 'experiment/plans/sonar-kd-rgbs2k-brass.md'
    {'stage': stage, 'camera': camera, 'baselines': baselines, 'students': lambda: students(args.kd_branch), 'status': status,
     'collect-development': collect_development, 'test': test, 'collect-test': collect_test}[args.action]()
