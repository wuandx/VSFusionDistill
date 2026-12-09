"""Launch the predeclared flyby and bbox-KD follow-up queues."""

from argparse import ArgumentParser
from pathlib import Path
import json
from shlex import quote
import shutil
import subprocess
from tempfile import TemporaryDirectory

from deploy_camera_teacher_6_2_2 import CKPT as REMOTE_M
from deploy_sonar_recording_holdout import TASK as PRIOR_TASK
from deploy_sonar_students_2655 import AB, CAMERA, ENV, LIB, LIBRARY, LOCAL, REPO, ROOT, S_CHECKPOINT, SOURCE, TC
from deploy_sonar_students_2655 import bash, install, powershell, read_remote, sha
from prepare_scene_baselines import dump
from sonar_kd_followup_data import freeze


RUN = LOCAL / 'ap50-followup'
PROTOCOL = ROOT / 'experiment/plans/sonar-kd-ap50-experiments.md'
REMOTE_ROOT = '/root/wzl/sonar-ap50-flyby'
REMOTE_TASK = 'UXOSonarAP50Flyby'
FILES = ('sonar_kd_followup_data.py', 'run_sonar_kd_followup.py', 'run_camera_teacher_6_2_2.py',
         'run_sonar_teacher_cmold_2655.py', 'sonar_response_kd_runtime.py', 'sonar_2655_combinations_runtime.py')


def prepare(destination, mode):
    destination.mkdir()
    shutil.copyfile(PROTOCOL, destination / 'protocol.md')
    dump(destination / 'freeze.json', freeze(SOURCE, destination / 'protocol.md', mode))


def remote():
    destination = RUN / 'flyby'
    prepare(destination, 'flyby')
    with TemporaryDirectory() as temporary:
        launcher = Path(temporary) / 'run.sh'
        launcher.write_text(f'''#!/bin/bash
set -Eeuo pipefail
cd {REMOTE_ROOT}
exec > queue.log 2>&1
export PYTHONPATH="$PWD/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir worker-tmp
export TMPDIR="$PWD/worker-tmp"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
worker=(/usr/bin/python3 -B -u scripts/run_sonar_kd_followup.py)
common=(--root "$PWD" --repo {REPO} --m-init {REMOTE_M} --s-init {S_CHECKPOINT})
"${{worker[@]}}" stage "${{common[@]}}" --parent-layout --camera-parent {CAMERA}/data --sonar-parent {TC}/data
echo staged
"${{worker[@]}}" camera "${{common[@]}}" > camera.log 2>&1
"${{worker[@]}}" t "${{common[@]}}" > sonar-teacher.log 2>&1
echo teachers-completed
for seed in 0 1; do
 for method in a b c; do
  "${{worker[@]}}" "$method" "${{common[@]}}" --seed "$seed" > "$method-seed-$seed.log" 2>&1
 done
done
echo primary-students-completed
''', encoding='utf-8', newline='\n')
        payload = {f'scripts/{name}': LIBRARY / name for name in FILES}
        payload.update({'protocol.md': destination / 'protocol.md', 'freeze.json': destination / 'freeze.json', 'run.sh': launcher})
        hashes = {name: sha(path) for name, path in payload.items()}
        checks = '\n'.join(f'test "$(sha256sum {REMOTE_ROOT}/{name} | cut -d " " -f1)" = {digest}' for name, digest in hashes.items())
        install(payload, f'''mkdir {REMOTE_ROOT}
tar --no-same-owner -m -xf "$incoming" -C {REMOTE_ROOT}
{checks}
bash -n {REMOTE_ROOT}/run.sh
''')
    dump(destination / 'deployment.json', dict(remote_root=REMOTE_ROOT, task=REMOTE_TASK, hashes=hashes))
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$prior = Get-ScheduledTask -TaskName '{PRIOR_TASK}'
$act = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE_ROOT}/run.sh'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 2)
Register-ScheduledTask -TaskName '{REMOTE_TASK}' -Principal $prior.Principal -Action $act -Settings $settings | Out-Null
Start-ScheduledTask -TaskName '{REMOTE_TASK}'
(Get-ScheduledTask -TaskName '{REMOTE_TASK}').State
''').strip())


def wsl_path(path):
    result = subprocess.check_output(['wsl.exe', '-d', 'Ubuntu-22.04', '-e', 'wslpath', '-a', path.as_posix()],
                                     encoding='utf-8').strip()
    assert result.startswith('/mnt/')
    return result


def parallel_sonar_teacher():
    destination = RUN / 'flyby'
    base = json.loads((destination / 'deployment.json').read_bytes())
    assert not (destination / 'parallel-teacher.json').exists()
    task = REMOTE_TASK + 'SonarTeacher'
    runner = LIBRARY / 'run_sonar_kd_followup.py'
    before = base['hashes']['scripts/run_sonar_kd_followup.py']
    with TemporaryDirectory() as temporary:
        launch = Path(temporary) / 'parallel-teacher.sh'
        launch.write_text(f'''#!/bin/bash
set -Eeuo pipefail
cd {REMOTE_ROOT}
exec > sonar-teacher-parallel.log 2>&1
export PYTHONPATH="$PWD/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir t-worker-tmp
export TMPDIR="$PWD/t-worker-tmp"
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 11264 )); then echo "Concurrent sonar teacher deferred: $free MiB free"; exit 0; fi
exec /usr/bin/python3 -B -u scripts/run_sonar_kd_followup.py t --root "$PWD" --repo {REPO} \\
 --m-init {REMOTE_M} --s-init {S_CHECKPOINT}
''', encoding='utf-8', newline='\n')
        install({'parallel-teacher.sh': launch, 'run_sonar_kd_followup.py': runner}, f'''cd {REMOTE_ROOT}
test ! -e t/train/status.json
test -f camera-teacher/train/resolved_config.py
test "$(sha256sum scripts/run_sonar_kd_followup.py | cut -d ' ' -f1)" = {before}
mkdir revisions
tar --no-same-owner -m -xf "$incoming" -C revisions
bash -n revisions/parallel-teacher.sh
test "$(sha256sum revisions/run_sonar_kd_followup.py | cut -d ' ' -f1)" = {sha(runner)}
cp -p scripts/run_sonar_kd_followup.py revisions/initial-run_sonar_kd_followup.py
cp -p revisions/run_sonar_kd_followup.py scripts/run_sonar_kd_followup.next
mv -T scripts/run_sonar_kd_followup.next scripts/run_sonar_kd_followup.py
''')
        dump(destination / 'parallel-teacher.json', dict(task=task, prior_runner_sha256=before,
             runner_sha256=sha(runner), launcher_sha256=sha(launch), start_free_memory_mib=11264))
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$prior = Get-ScheduledTask -TaskName '{REMOTE_TASK}'
$act = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE_ROOT}/revisions/parallel-teacher.sh'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 2)
Register-ScheduledTask -TaskName '{task}' -Principal $prior.Principal -Action $act -Settings $settings | Out-Null
Start-ScheduledTask -TaskName '{task}'
(Get-ScheduledTask -TaskName '{task}').State
''').strip())


def start_ready_baseline():
    """Use the slot freed by camera M for A while acoustic M finishes."""
    destination = RUN / 'flyby'
    receipt = json.loads((destination / 'student-parallel-revision.json').read_bytes())
    assert not (destination / 'early-baseline.json').exists()
    runner = LIBRARY / 'run_sonar_kd_followup.py'
    task = REMOTE_TASK + 'EarlyBaseline'
    with TemporaryDirectory() as temporary:
        launch = Path(temporary) / 'early-baseline.sh'
        launch.write_text(f'''#!/bin/bash
set -Eeuo pipefail
cd {REMOTE_ROOT}
exec > a-early-seed-0.log 2>&1
export PYTHONPATH="$PWD/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir a-worker-tmp
export TMPDIR="$PWD/a-worker-tmp"
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 6500 )); then echo "Baseline deferred: $free MiB free"; exit 0; fi
exec /usr/bin/python3 -B -u scripts/run_sonar_kd_followup.py a --root "$PWD" --repo {REPO} \\
 --m-init {REMOTE_M} --s-init {S_CHECKPOINT} --seed 0
''', encoding='utf-8', newline='\n')
        install({'early-baseline.sh': launch, 'run_sonar_kd_followup.py': runner}, f'''cd {REMOTE_ROOT}
test ! -e seed-0/a/preflight
/usr/bin/python3 -B -c 'import json; assert json.load(open("camera-teacher/train/status.json"))["status"] == "completed"; assert json.load(open("t/train/status.json"))["status"] == "training"'
test "$(sha256sum scripts/run_sonar_kd_followup.py | cut -d ' ' -f1)" = {receipt['worker']}
mkdir revisions/early-baseline
tar --no-same-owner -m -xf "$incoming" -C revisions/early-baseline
bash -n revisions/early-baseline/early-baseline.sh
cp -p scripts/run_sonar_kd_followup.py revisions/early-baseline/previous-runner.py
cp revisions/early-baseline/run_sonar_kd_followup.py scripts/run_sonar_kd_followup.next
mv -T scripts/run_sonar_kd_followup.next scripts/run_sonar_kd_followup.py
''')
        dump(destination / 'early-baseline.json', dict(task=task, prior_runner_sha256=receipt['worker'],
             runner_sha256=sha(runner), launcher_sha256=sha(launch), start_free_memory_mib=6500))
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$prior = Get-ScheduledTask -TaskName '{REMOTE_TASK}'
$act = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE_ROOT}/revisions/early-baseline/early-baseline.sh'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 2)
Register-ScheduledTask -TaskName '{task}' -Principal $prior.Principal -Action $act -Settings $settings | Out-Null
Start-ScheduledTask -TaskName '{task}'
(Get-ScheduledTask -TaskName '{task}').State
''').strip())


def start_ready_cmold():
    """Start seed-0 CMOLD while the corresponding baseline is still training."""
    destination = RUN / 'flyby'
    receipt = json.loads((destination / 'early-baseline.json').read_bytes())
    task = REMOTE_TASK + 'CMOLDSeed0'
    proof = bash(f'''set -Eeuo pipefail
cd {REMOTE_ROOT}
test ! -e seed-0/c
test ! -e parallel-c-seed-0.log
test "$(sha256sum revisions/early-baseline/early-baseline.sh | cut -d ' ' -f1)" = {receipt['launcher_sha256']}
/usr/bin/python3 -B - <<'PY'
import json
from pathlib import Path
assert json.loads(Path('t/train/status.json').read_bytes())['status'] == 'completed'
assert json.loads(Path('seed-0/a/train/status.json').read_bytes())['status'] == 'training'
launch = Path('revisions/early-baseline/early-baseline.sh').read_text()
launch = launch.replace('a-early-seed-0.log', 'parallel-c-seed-0.log').replace('a-worker-tmp', 'c-worker-tmp')
launch = launch.replace('free < 6500', 'free < 8000').replace('run_sonar_kd_followup.py a --root', 'run_sonar_kd_followup.py c --root')
with Path('revisions/early-baseline/early-cmold.sh').open('x') as stream:
    stream.write(launch)
PY
bash -n revisions/early-baseline/early-cmold.sh
sha256sum revisions/early-baseline/early-cmold.sh
''').split()[0]
    dump(destination / 'early-cmold.json', dict(task=task, launcher_sha256=proof))
    print(powershell(f'''$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$prior = Get-ScheduledTask -TaskName '{REMOTE_TASK}'
$act = New-ScheduledTaskAction -Execute 'C:/Windows/System32/wsl.exe' -Argument '-d Ubuntu-22.04 -u root -e bash {REMOTE_ROOT}/revisions/early-baseline/early-cmold.sh'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 2)
Register-ScheduledTask -TaskName '{task}' -Principal $prior.Principal -Action $act -Settings $settings | Out-Null
Start-ScheduledTask -TaskName '{task}'
(Get-ScheduledTask -TaskName '{task}').State
''').strip())


def local(retry=False):
    destination = RUN / 'bbox-kd'
    if retry:
        assert not (destination / 't/train').exists() and not (destination / 't/preflight').exists()
        failed = destination / 'attempts/missing-repo-config'
        failed.mkdir(parents=True)
        for name in ('queue.log', 't.log', 'run.sh', 'deployment.json'):
            (destination / name).rename(failed / name)
    assert not (destination / 'deployment.json').exists()
    if destination.exists():
        assert (destination / 'protocol.md').read_bytes() == PROTOCOL.read_bytes()
        assert json.loads((destination / 'freeze.json').read_bytes()) == freeze(SOURCE, PROTOCOL, 'full')
    else:
        prepare(destination, 'full')
    scripts = destination / 'scripts'
    scripts.mkdir(exist_ok=True)
    for name in FILES:
        shutil.copyfile(LIBRARY / name, scripts / name)
    architecture = destination / 'camera-architecture.py'
    shutil.copyfile(ROOT / 'runs/camera-teacher-train2655-val885/train/resolved_config.py', architecture)
    root = wsl_path(destination)
    baseline_lib = wsl_path(LIBRARY)
    source = wsl_path(SOURCE)
    checkpoints = wsl_path(ROOT / 'runs/recording-repartition-5890/assets')
    repo = wsl_path(ROOT.parent / '声呐目标检测/code/VSFusionDistill')
    py = '/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python'
    launch = destination / 'run.sh'
    launch.write_text(f'''#!/bin/bash
set -Eeuo pipefail
cd {quote(root)}
exec > queue.log 2>&1
export PATH="/usr/lib/wsl/lib:$PATH" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/scripts":{quote(baseline_lib)}:{quote(repo)}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p worker-tmp
export TMPDIR="$PWD/worker-tmp"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
worker=({quote(py)} -B -u scripts/run_sonar_kd_followup.py)
common=(--root "$PWD" --repo {quote(repo)} --m-init {quote(checkpoints + '/yolox_m_coco_backbone_neck.pth')}
 --s-init {quote(checkpoints + '/yolox_s_coco.pth')} --camera-architecture "$PWD/camera-architecture.py"
 --gpu 'NVIDIA GeForce RTX 5060 Ti')
if [[ ! -f sonar-data/dataset-freeze.json ]]; then
 "${{worker[@]}}" stage "${{common[@]}}" --modalities sonar --sonar-parent {quote(source)}
fi
echo staged
for method in t a b b-no-box b-box; do
 "${{worker[@]}}" "$method" "${{common[@]}}" > "$method.log" 2>&1
done
echo seed-0-completed
''', encoding='utf-8', newline='\n')
    subprocess.run(['wsl.exe', '-d', 'Ubuntu-22.04', '--', 'bash', '-n', root + '/run.sh'], check=True)
    dump(destination / 'deployment.json', dict(service='sonar-ap50-bbox-kd', hashes={p.name: sha(p) for p in scripts.iterdir()},
                                               launcher_sha256=sha(launch), camera_architecture_sha256=sha(architecture)))
    subprocess.run(['wsl.exe', '-d', 'Ubuntu-22.04', '--', 'systemd-run', '--user', '--unit=sonar-ap50-bbox-kd',
                    '--collect', '/bin/bash', root + '/run.sh'], check=True)


def status():
    def local_state(path):
        if not path.is_file():
            return None
        values = json.loads(path.read_bytes())
        return {k: values[k] for k in ('status', 'updates', 'completed_epochs', 'error') if k in values}

    local_root = RUN / 'bbox-kd'
    local_rows = {p.parent.parent.relative_to(local_root).as_posix(): local_state(p)
                  for p in local_root.glob('**/train/status.json')}
    remote_state = json.loads(bash(f'''cd {REMOTE_ROOT}
python3 -B - <<'PY'
from pathlib import Path
import json
loc = Path('.')
rows = {{}}
for p in loc.glob('**/train/status.json'):
    values = json.loads(p.read_bytes())
    rows[p.parent.parent.as_posix()] = {{k: values[k] for k in ('status','updates','completed_epochs','error') if k in values}}
print(json.dumps(dict(arms=rows, objectness_scored=Path('scored-objectness/comparisons.json').is_file())))
PY
'''))
    archive = ROOT / 'DataSet/sources/rgbs2k/RGBS2K.zip'
    partial = archive.with_suffix('.zip.part')
    downloaded = archive if archive.is_file() else partial
    state = {'5090': remote_state['arms'], '5060_Ti': local_rows, 'objectness_scored': remote_state['objectness_scored'],
             'rgbs2k': dict(verified=archive.is_file(), bytes=downloaded.stat().st_size if downloaded.is_file() else 0)}
    print(json.dumps(state, indent=2))


def score_flyby():
    print(bash(f'''set -Eeuo pipefail
cd {REMOTE_ROOT}
if [[ ! -f scored/teacher-availability.json ]]; then
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  test ! -e scored
  export PYTHONPATH="$PWD/scripts:{AB}/tools/baselines:{TC}/tools/baselines:{REPO}:{ENV}:{LIB}"
  /usr/bin/python3 -B -u scoring-v2/score_sonar_kd_flyby.py --root "$PWD" --repo {REPO} \
    --output "$PWD/scored" --teacher-check > scoring.log 2>&1
fi
test -f scored/teacher-availability.json
''').strip())
    methods = ('a', 'b', 'c')
    collect_flyby('scored', methods, teachers=True)


def collect_flyby(folder, methods, *, teachers=False):
    destination = RUN / 'flyby'
    fixed = (f'{folder}/weights-freeze.json', f'{folder}/comparisons.json')
    branches = tuple(f'seed-{seed}/{m}' for seed in (0, 1) for m in methods)
    if teachers:
        fixed += (f'{folder}/teacher-availability.json',)
        branches += ('t', 'camera-teacher')
    if folder == 'scored-objectness':
        fixed += ('seed-0/c-obj/train/status.json', 'seed-1/c-obj/train/status.json')
    batches = [fixed]
    for branch in branches:
        files = ('metrics.json', 'predictions.json') if branch == 'camera-teacher' else ('metrics.json', 'predictions.json', 'summary.json')
        batches.append(tuple(f'{folder}/{branch}/{f}' for f in files))
    for names in batches:
        for k, data in read_remote(REMOTE_ROOT, names).items():
            file = destination / k
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(data)


def score_local(seed):
    root = wsl_path(RUN / 'bbox-kd')
    script = wsl_path(ROOT / 'tools/analysis/score_sonar_bbox_ablation.py')
    lib = wsl_path(LIBRARY)
    python = '/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python'
    methods = ['a', 'b', 'b-no-box'] if seed == 1 else ['a', 'b', 'b-no-box', 'b-box']
    subprocess.run(['wsl.exe', '-d', 'Ubuntu-22.04', '-e', 'env', f'PYTHONPATH={lib}', python, '-B', script,
                    '--root', root, '--seed', str(seed), '--methods', *methods,
                    '--output', f'{root}/scores-seed-{seed}.json'], check=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('device', choices=('remote', 'remote-parallel-teacher', 'remote-ready-baseline', 'remote-ready-cmold',
                                          'local', 'local-retry', 'status',
                                          'score-flyby', 'collect-objectness', 'score-local'))
    parser.add_argument('--seed', type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    {'remote': remote, 'local': local, 'local-retry': lambda: local(retry=True),
     'remote-parallel-teacher': parallel_sonar_teacher, 'remote-ready-baseline': start_ready_baseline,
     'remote-ready-cmold': start_ready_cmold,
     'status': status, 'score-flyby': score_flyby,
     'collect-objectness': lambda: collect_flyby('scored-objectness', ('a', 'c-obj')),
     'score-local': lambda: score_local(args.seed)}[args.device]()
