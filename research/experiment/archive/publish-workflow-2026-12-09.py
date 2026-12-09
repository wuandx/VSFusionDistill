"""Export the December 9, 2026 workflow update into a clean publication worktree."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from urllib.parse import unquote


RECORD = {'.md', '.json', '.jsonl', '.csv', '.tsv', '.txt', '.py', '.yaml', '.yml', '.sh', '.log'}
CODE = {'.py', '.sh', '.ps1', '.md', '.html', '.js', '.css'}
RUNTIME_DIRS = {
    '__pycache__', 'images', 'previews', 'vis_data', 'work_dirs', 'data',
    'results', 'work', 'checkpoints', 'node_modules', '.venv', 'logs',
    'ranges', 'b1-warm',
}
RUNS = (
    'da-cmold-phase0', 'da-cmold-phase1', 'da-cmold-phase2', 'da-cmold-phase25',
    'sonar-core420', 'sonar-teacher-cmold-2655', 'camera-teacher-train2655-val885',
    'cmold-topk-4787', 'recording-paper-scale', 'recording-repartition-5890',
    'kd-camera-blur', 'kd-clear',
)
DATA = Path('DataSet/paired_scene_coverage_compact/recording-repartition')
ARCHIVE = (
    'cmold-2077-paper-alignment', 'cmold-instance-aligned-kd-2077',
    'cmold-reproduction-gap', 'cmold-single-loss', 'sonar-human-pseudo-kd',
    'recording-paper-scale', 'camera-test885-recording-audit',
    'camera-test-iou-audit', 'camera-precision-cause-controls',
    'camera-precision-next', 'recording-camera-diagnostics',
    'recording-camera-localization-followup', 'recording-repartition-kd-diagnostics',
    'sonar-2655-paper-code-audit', 'sonar-2655-kd-mechanisms',
    'grenade-val-reference-control', 'kd-clear-test608-diagnostics',
)
DASHBOARD = (
    'README.md', 'monitor.py', 'server.py', 'test_monitor.py', 'remote_probe.py',
    'combination_probe.py', 'legacy_results.py', 'recent_results.py',
    'research_results.py', 'import_history.py', 'import_legacy_results.py',
    'recent-camera-coverage.json', 'start.ps1', 'start-at-logon.ps1',
)
LINK = re.compile(r'(!?\[[^\]\n]*\]\()([^)\n]+)(\))')
ENDPOINT = re.compile(r'http://60\.204\.237\.62:8420/[^)\s>]*')
HOSTS = {
    'workstation.example.invalid': 'workstation.example.invalid',
    'dashboard.example.invalid': 'dashboard.example.invalid',
    'winhost.example.invalid': 'winhost.example.invalid',
}


def digest(data):
    return sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def select_files(source):
    selected = set()

    def include(directory, extensions):
        base = source / directory
        if not base.is_dir():
            return
        for root_str, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in RUNTIME_DIRS]
            root_path = Path(root_str)
            for fname in filenames:
                path = root_path / fname
                if path.suffix.lower() in extensions and not path.is_symlink():
                    try:
                        size = path.stat().st_size
                    except OSError:
                        continue
                    if size < 15_000_000:
                        selected.add(path.relative_to(source))

    for name in RUNS:
        include(Path('runs') / name, RECORD)
    for name in ARCHIVE:
        include(Path('experiment/archive') / name, RECORD)
    include('experiment/plans', {'.md'})
    include('复现/sonar-paper-alignment', RECORD)
    include('复现/cmold-independent', RECORD)
    include('复现/repository-publication', RECORD)
    include('paper/figures', {'.png', '.py', '.md'})
    for name in ('recording-pairs-6-2-2', 'equal-pairs-68', 'recording-pairs-cap85',
                 'coverage-first-pairs', 'recording-pairs-110-topup', 'span-reviewed-pairs'):
        subdir = source / DATA / name
        if subdir.is_dir():
            for path in subdir.iterdir():
                if path.is_file() and path.suffix in RECORD and path.stat().st_size < 15_000_000:
                    selected.add(path.relative_to(source))
    include('DataSet/reviews/sonar-human-pseudo-kd', RECORD | {'.ps1', '.html'})
    include('DataSet/reviews/uxo-4425-pair-review', RECORD | {'.html', '.js'})
    include('DataSet/reviews/uxo_capture_split', RECORD)
    include('DataSet/sources/rgbs2k', {'.md', '.json', '.txt'})
    for name in ('baselines', 'analysis', 'annotation'):
        include(Path('tools') / name, CODE)
    include('tools/maintenance', {'.py', '.md', '.sh'})
    selected.update(Path('dashboard') / name for name in DASHBOARD if (source / 'dashboard' / name).is_file())
    include('dashboard/static', CODE)
    selected.update(Path(name) for name in (
        'runs/da-cmold-phase26/selftest.json',
        'paper/da_cmold_manuscript.md',
        'paper/da_cmold_paper_notes.md',
        'paper/声呐辅助标注.md',
        'experiment/archive/camera-teacher-experiment-index.md',
        'experiment/archive/publish-workflow-2026-11-30.py',
        'experiment/archive/publish-workflow-2026-12-09.py',
        'related_work/uxo/sd-fhd-trace/matches.csv',
        'DataSet/reviews/README.md',
        'tools/README.md',
        'tools/maintenance/README.md',
        'runs/README.md',
        '复现/README.md',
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
        Path('experiment/results-2026-12-09.md'): ('experiment/results.md', '实验结果记录（截至 2026-12-09）', '2026-11-30'),
        Path('experiment/evaluation-2026-12-09.md'): ('experiment/evaluation.md', '测评协议记录（截至 2026-12-09）', '2026-11-30'),
        Path('handoff-2026-12-09.md'): ('handoff.md', '当前工作交接（截至 2026-12-09）', '2026-11-30'),
    }
    files.update((dest, Path(info[0])) for dest, info in excerpts.items())
    rewrites = [item for item in json.loads(rewrite_path.read_text(encoding='utf-8'))
                if not item['file'].startswith('research/') or Path(item['file'][9:]) not in files]
    available = {(root / path).resolve() for path in files}
    available.update(path.parent for path in tuple(available))
    for path in tuple(available):
        available.update(parent for parent in path.parents if parent.is_relative_to(root))
    redirects = {
        (root / 'experiment/results.md').resolve(): root / 'experiment/results-2026-12-09.md',
        (root / 'experiment/evaluation.md').resolve(): root / 'experiment/evaluation-2026-12-09.md',
        (root / 'handoff.md').resolve(): root / 'handoff-2026-12-09.md',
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
                if href.startswith('file://'):
                    new = os.path.relpath(root / 'ARTIFACTS.md', path.parent).replace('\\', '/') + '#workflow-local-artifacts'
                    rewrites.append({'file': published, 'original_target': href, 'published_target': new})
                    return prefix + new + suffix
                name, _, fragment = href.partition('#')
                target = (path.parent / unquote(name).replace('\\', '/')).resolve()
                if target in redirects:
                    target = redirects[target]
                    new = os.path.relpath(target, path.parent).replace('\\', '/')
                    if fragment:
                        new = new + '#' + fragment
                    rewrites.append({'file': published, 'original_target': href, 'published_target': new})
                    return prefix + new + suffix
                if target.is_relative_to(checkout) and (target in available or target.exists()):
                    return match.group()
                new = os.path.relpath(root / 'ARTIFACTS.md', path.parent).replace('\\', '/') + '#workflow-local-artifacts'
                rewrites.append({'file': published, 'original_target': href, 'published_target': new})
                return prefix + new + suffix

            updated = LINK.sub(rewrite, data.decode('utf-8-sig')).encode('utf-8')
            if data != updated:
                changes.append('publication links')
                data = updated

        for address, replacement in HOSTS.items():
            updated = data.replace(address.encode(), replacement.encode())
            if data != updated:
                if 'workstation endpoint redaction' not in changes:
                    changes.append('workstation endpoint redaction')
                data = updated

        path.write_bytes(data)
        records[published] = {
            'source': origin.as_posix(),
            'published': published,
            'source_sha256': digest(raw),
            'transformation': ', '.join(changes) or 'copy',
            'published_sha256': digest(data),
        }

    manifest['records'] = sorted(records.values(), key=lambda item: item['published'])
    manifest['latest_workflow_update'] = '2026-12-09'
    write_json(manifest_path, manifest)
    write_json(rewrite_path, rewrites)
    print(f'Exported {len(files)} workflow files; total manifest records: {len(manifest["records"])}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    arguments = parser.parse_args()
    main(Path(__file__).resolve().parents[2], arguments.checkout.resolve())
