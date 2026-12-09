"""Export the November 30 workflow update into a clean publication worktree."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from urllib.parse import unquote


RECORD = {'.md', '.json', '.jsonl', '.csv', '.tsv', '.txt', '.py', '.yaml', '.yml', '.sh'}
CODE = {'.py', '.sh', '.ps1', '.md', '.html', '.js', '.css'}
RUNTIME_DIRS = {'__pycache__', 'images', 'previews', 'vis_data', 'work_dirs', 'data', 'results', 'work'}
RUNS = (
    'sonar-teacher-cmold-2655', 'camera-teacher-train2655-val885', 'cmold-topk-4787',
    'recording-paper-scale', 'recording-repartition-5890', 'kd-camera-blur', 'kd-clear',
)
DATA = Path('DataSet/paired_scene_coverage_compact/recording-repartition')
ARCHIVE = (
    'camera-test885-recording-audit', 'camera-test-iou-audit', 'camera-precision-cause-controls',
    'camera-precision-next', 'recording-camera-diagnostics', 'recording-camera-localization-followup',
    'recording-repartition-kd-diagnostics', 'sonar-2655-paper-code-audit', 'sonar-2655-kd-mechanisms',
    'grenade-val-reference-control', 'kd-clear-test608-diagnostics',
)
MAINTENANCE = (
    '*2655*.py', '*holdout*.py', '*6_2_2.py', 'evaluate_camera*py', '*sampling*py',
    '*test885*.py', 'launch_5090_scheduled.py', 'recording_paper_scale*py',
    'build_coverage_first_uxo_pairs.py', 'build_equal_recording_pairs.py', 'build_paired_gopro_split.py',
    'cap_uxo_recording_pairs.py', 'topup_uxo_recording_pairs.py', 'review_sparse_uxo_pairs.py',
    'survey_sparse_uxo_spans.py', 'sync_recording_repartition_test_5090.py',
)
DASHBOARD = (
    'monitor.py', 'server.py', 'test_monitor.py', 'remote_probe.py', 'combination_probe.py',
    'legacy_results.py', 'recent_results.py', 'import_history.py', 'import_legacy_results.py',
    'recent-camera-coverage.json', 'start.ps1',
)
LINK = re.compile(r'(!?\[[^\]\n]*\]\()([^)\n]+)(\))')
ENDPOINT = re.compile(r'http://60\.204\.237\.62:8420/[^)\s>]*')
HOSTS = {'workstation.example.invalid': 'workstation.example.invalid', 'dashboard.example.invalid': 'dashboard.example.invalid'}


def digest(data):
    return sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def select_files(source):
    selected = set()

    def include(directory, extensions):
        for path in (source / directory).rglob('*'):
            relative = path.relative_to(source)
            if (path.is_file() and not path.is_symlink() and RUNTIME_DIRS.isdisjoint(relative.parts)
                    and path.suffix.lower() in extensions and path.stat().st_size < 15_000_000):
                selected.add(relative)

    for name in RUNS:
        include(Path('runs') / name, RECORD)
    for name in ARCHIVE:
        include(Path('experiment/archive') / name, RECORD)
    include('experiment/plans', {'.md'})
    include('复现/sonar-paper-alignment', RECORD)
    for name in ('recording-pairs-6-2-2', 'equal-pairs-68', 'recording-pairs-cap85',
                 'coverage-first-pairs', 'recording-pairs-110-topup', 'span-reviewed-pairs'):
        for path in (source / DATA / name).iterdir():
            if path.is_file() and path.suffix in RECORD and path.stat().st_size < 15_000_000:
                selected.add(path.relative_to(source))
    for name in ('baselines', 'analysis', 'annotation'):
        include(Path('tools') / name, CODE)
    for pattern in MAINTENANCE:
        selected.update(path.relative_to(source) for path in (source / 'tools/maintenance').glob(pattern))
    selected.update(Path('dashboard') / name for name in DASHBOARD)
    include('dashboard/static', CODE)
    selected.update(Path(name) for name in (
        'experiment/archive/camera-teacher-experiment-index.md',
        'related_work/uxo/sd-fhd-trace/matches.csv',
        'tools/README.md', 'tools/maintenance/README.md', 'runs/README.md',
    ) if (source / name).is_file())
    return {path: path for path in selected}


def main(source, checkout):
    root = checkout / 'research'
    manifest_path = root / 'publication-manifest.json'
    rewrite_path = root / 'publication-link-rewrites.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    records = {item['published']: item for item in manifest['records']}
    files = select_files(source)
    excerpts = {
        Path('experiment/results-2026-11-30.md'): ('experiment/results.md', '实验结果记录', '2026-11-20'),
        Path('experiment/evaluation-2026-11-30.md'): ('experiment/evaluation.md', '测评协议记录', '2026-11-20'),
        Path('handoff-2026-11-30.md'): ('handoff.md', '当前工作交接', '2026-11-28'),
    }
    files.update((dest, Path(info[0])) for dest, info in excerpts.items())
    rewrites = [item for item in json.loads(rewrite_path.read_text(encoding='utf-8'))
                if not item['file'].startswith('research/') or Path(item['file'][9:]) not in files]
    available = {(root / path).resolve() for path in files}
    available.update(path.parent for path in tuple(available))
    for path in tuple(available):
        available.update(parent for parent in path.parents if parent.is_relative_to(root))
    redirects = {
        (root / 'experiment/results.md').resolve(): root / 'experiment/results-2026-11-30.md',
        (root / 'experiment/evaluation.md').resolve(): root / 'experiment/evaluation-2026-11-30.md',
        (root / 'handoff.md').resolve(): root / 'handoff-2026-11-30.md',
    }

    for dest, origin in sorted(files.items()):
        path = root / dest
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = (source / origin).read_bytes()
        data = raw
        changes = []
        published = path.relative_to(checkout).as_posix()
        if dest in excerpts:
            _, heading, stop = excerpts[dest]
            lines = raw.decode('utf-8-sig').splitlines()
            end = next(index for index, line in enumerate(lines) if line.startswith(f'## {stop}'))
            data = (f'# {heading}\n\n' + '\n'.join(lines[:end]).strip() + '\n').encode('utf-8')
            changes.append('recent sections')

        if dest.suffix == '.md':
            def rewrite(match):
                prefix, shown, suffix = match.groups()
                href = shown.strip().removeprefix('<').removesuffix('>')
                if href.startswith(('https://', 'http://', 'mailto:', '#', 'app://', 'codex://')):
                    if ENDPOINT.fullmatch(href):
                        return prefix.removeprefix('!').removesuffix('(') + '（历史看板）'
                    return match.group()
                name, _, fragment = href.partition('#')
                target = (path.parent / unquote(name).replace('\\', '/')).resolve()
                if target in redirects and fragment:
                    target = redirects[target]
                    new = os.path.relpath(target, path.parent).replace('\\', '/') + '#' + fragment
                elif target.is_relative_to(checkout) and (target in available or target.exists()):
                    return match.group()
                else:
                    new = os.path.relpath(root / 'ARTIFACTS.md', path.parent).replace('\\', '/') + '#workflow-local-artifacts'
                rewrites.append({'file': published, 'original_target': href,
                                 'published_target': new})
                return prefix + new + suffix

            updated = LINK.sub(rewrite, data.decode('utf-8-sig')).encode('utf-8')
            if data != updated:
                changes.append('publication links')
                data = updated

        for address, replacement in HOSTS.items():
            updated = data.replace(address.encode(), replacement.encode())
            if data != updated:
                changes.append('workstation endpoint redaction')
                data = updated

        path.write_bytes(data)
        records[published] = {'source': origin.as_posix(), 'published': published,
                              'source_sha256': digest(raw), 'transformation': ', '.join(changes) or 'copy',
                              'published_sha256': digest(data)}

    manifest['records'] = sorted(records.values(), key=lambda item: item['published'])
    manifest['latest_workflow_update'] = '2026-11-30'
    write_json(manifest_path, manifest)
    write_json(rewrite_path, rewrites)
    print(f'Exported {len(files)} workflow files')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    arguments = parser.parse_args()
    main(Path(__file__).resolve().parents[2], arguments.checkout.resolve())
