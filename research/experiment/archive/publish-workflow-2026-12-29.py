"""Export the December 29, 2026 workflow update into a clean publication worktree."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from urllib.parse import unquote


RECORD = {'.md', '.json', '.jsonl', '.csv', '.tsv', '.txt', '.py', '.yaml', '.yml', '.sh'}
RECORD_WITH_FIGS = RECORD | {'.png', '.svg'}
CODE = {'.py', '.sh', '.ps1', '.md', '.html', '.js', '.css'}
BINARY_EXTS = {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.pdf', '.gz'}
RUNTIME_DIRS = {
    '__pycache__', 'images', 'previews', 'vis_data', 'work_dirs', 'data',
    'results', 'work', 'checkpoints', 'node_modules', '.venv', 'logs',
    'ranges', 'reproduction', 'cache', 'legacy_snapshot', 'raw-890', 'frames',
}
RUNS = (
    'da-cmold-phase2', 'da-cmold-phase25', 'da-cmold-phase26', 'da-cmold-phase27',
    'da-cmold-geom', 'sonar-core-label-budget',
    'uxo-sonar-regime-shift', 'uxo-sonar-regime-kd', 'uxo-sonar-regime-kd-stage2',
    'uxo-sonar-regime-aux-kd', 'uxo-c2kd-sonar-regime', 'uxo-teacher-cache-info',
    'rgbs50-c2kd', 'uxo-sonar-regime-fusion-lite',
)
ARCHIVE = (
    'camera-sonar-decision-stages', 'marine-debris-c2kd-smoke',
    'paired-optical-class-confusion', 'sonar-human-pseudo-kd',
    'sonar-regime-aux-kd-seed8', 'sonar-regime-plan-review-20261214',
    'uxo-kd-transfer-audit', 'uxo-sonar-regime-split',
    'uxo-sonaraug-paper-review', 'uxo-wave6a-audit-20261219',
    'uxo-wave8a-frequency-audit', 'uxo-wave9a-gate4-review',
)
DASHBOARD = (
    'README.md', 'monitor.py', 'server.py', 'test_monitor.py', 'test_aux_kd_probe.py',
    'remote_probe.py', 'combination_probe.py', 'aux_kd_probe.py', 'c2kd_runs.py',
    'fusion_camera_probe.py', 'publish_regime_register.py',
    'legacy_results.py', 'recent_results.py', 'research_results.py',
    'import_history.py', 'import_legacy_results.py',
    'recent-camera-coverage.json', 'start.ps1', 'start-at-logon.ps1', 'restart.ps1',
)
RGBS50_META = (
    'exclusions.json', 'freeze.json', 'groups.json', 'links.json', 'warnings.json',
)
LINK = re.compile(r'(!?\[[^\]\n]*\]\()([^)\n]+)(\))')
ENDPOINT = re.compile(r'http://(?:60\.204\.237\.62|47\.120\.73\.55):8420/[^)\s>]*')
HOSTS = {
    'workstation.example.invalid': 'workstation.example.invalid',
    'dashboard.example.invalid': 'dashboard.example.invalid',
    'dashboard-legacy.example.invalid': 'dashboard-legacy.example.invalid',
    'winhost.example.invalid': 'winhost.example.invalid',
}


def digest(data):
    return sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def select_files(source):
    selected = set()

    def include(directory, extensions, extra_skip=()):
        base = source / directory
        if not base.is_dir():
            return
        skip = RUNTIME_DIRS | set(extra_skip)
        for root_str, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in skip]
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
        exts = RECORD_WITH_FIGS if name == 'uxo-sonar-regime-fusion-lite' else RECORD
        include(Path('runs') / name, exts)
    for name in ARCHIVE:
        include(Path('experiment/archive') / name, RECORD_WITH_FIGS)
    include('experiment/plans', {'.md'})
    include('复现/cmold-independent', RECORD)
    include('复现/repository-publication', RECORD)
    include('paper/figures', {'.png', '.py', '.md', '.csv', '.svg'})
    include('paper/计划', {'.md'})
    include('paper/组会', {'.md'})
    include('paper/探索', {'.md'})

    regime_split = source / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212'
    if regime_split.is_dir():
        for path in regime_split.iterdir():
            if path.is_file() and path.suffix.lower() in RECORD and path.stat().st_size < 15_000_000:
                selected.add(path.relative_to(source))

    for name in RGBS50_META:
        p = source / 'DataSet/sources/rgbs50' / name
        if p.is_file():
            selected.add(p.relative_to(source))

    for name in ('SOURCE.md', 'manifest.json'):
        p = source / 'DataSet/sources/uieb' / name
        if p.is_file():
            selected.add(p.relative_to(source))

    for name in ('baselines', 'analysis', 'annotation'):
        include(Path('tools') / name, CODE, extra_skip=('data', 'archive'))
    include('tools/maintenance', {'.py', '.md', '.sh'}, extra_skip=('data', 'archive'))

    selected.update(Path('dashboard') / name for name in DASHBOARD if (source / 'dashboard' / name).is_file())
    include('dashboard/static', CODE)

    selected.update(Path(name) for name in (
        'paper/da_cmold_manuscript.md',
        'paper/da_cmold_paper_notes.md',
        'paper/da_cmold_sonar_regime_manuscript.md',
        'paper/da_cmold_sonar_regime_talk.md',
        'paper/声呐辅助标注.md',
        'experiment/archive/camera-teacher-experiment-index.md',
        'experiment/archive/publish-workflow-2026-12-29.py',
        'related_work/notes/README.md',
        'related_work/notes/sonaraug-provenance.md',
        'DataSet/README.md',
        'DataSet/sources/README.md',
        'DataSet/paired_scene_coverage_compact/recording-repartition/README.md',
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
        Path('experiment/results-2026-12-29.md'): (
            'experiment/results.md',
            '实验结果记录（2026-12-09 晚至 2026-12-29）',
            '## 2026-12-09 · DA-CMOLD 阶段 2.5（seed 0）',
        ),
        Path('experiment/evaluation-2026-12-29.md'): (
            'experiment/evaluation.md',
            '测评协议记录（2026-12-10 至 2026-12-29）',
            '## 2026-12-07',
        ),
        Path('handoff-2026-12-29.md'): (
            'handoff.md',
            '当前工作交接（2026-12-09 晚至 2026-12-29）',
            '## 2026-12-09 · 当前代码、实验记录与 DA-CMOLD 工作稿已发布到 GitHub',
        ),
    }
    files.update((dest, Path(info[0])) for dest, info in excerpts.items())
    rewrites = [
        item for item in json.loads(rewrite_path.read_text(encoding='utf-8'))
        if not item['file'].startswith('research/') or Path(item['file'][9:]) not in files
    ]
    available = {(root / path).resolve() for path in files}
    available.update(path.parent for path in tuple(available))
    for path in tuple(available):
        available.update(parent for parent in path.parents if parent.is_relative_to(root))
    redirects = {
        (root / 'experiment/results.md').resolve(): root / 'experiment/results-2026-12-29.md',
        (root / 'experiment/evaluation.md').resolve(): root / 'experiment/evaluation-2026-12-29.md',
        (root / 'handoff.md').resolve(): root / 'handoff-2026-12-29.md',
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
            end = next(index for index, line in enumerate(lines) if line.startswith(stop))
            data = (f'# {heading}\n\n' + '\n'.join(lines[:end]).strip() + '\n').encode('utf-8')
            changes.append('recent sections')

        if dest.suffix.lower() == '.md':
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

        if dest.suffix.lower() not in BINARY_EXTS:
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

    # Prune historical .log ghost records that were ignored by root .gitignore in earlier commits
    pruned_logs = [
        k for k, v in list(records.items())
        if k.endswith('.log') and not (checkout / k).is_file()
    ]
    for k in pruned_logs:
        del records[k]

    # Repair dangling historical .log links in previously published markdown files
    repaired_md = 0
    for md_path in sorted(root.rglob('*.md')):
        published = md_path.relative_to(checkout).as_posix()
        if Path(published[9:]) in files:
            continue
        raw_md = md_path.read_bytes()
        text_md = raw_md.decode('utf-8-sig')

        def fix_missing_log(match):
            prefix, shown, suffix = match.groups()
            href = shown.strip().removeprefix('<').removesuffix('>')
            if href.startswith(('https://', 'http://', 'mailto:', '#', 'app://', 'codex://', 'file://')):
                return match.group()
            name, _, _ = href.partition('#')
            if not name.lower().endswith('.log'):
                return match.group()
            target = (md_path.parent / unquote(name).replace('\\', '/')).resolve()
            if target.exists():
                return match.group()
            new = os.path.relpath(root / 'ARTIFACTS.md', md_path.parent).replace('\\', '/') + '#workflow-local-artifacts'
            rewrites.append({'file': published, 'original_target': href, 'published_target': new})
            return prefix + new + suffix

        updated_md = LINK.sub(fix_missing_log, text_md).encode('utf-8')
        if updated_md != raw_md:
            md_path.write_bytes(updated_md)
            repaired_md += 1
            if published in records:
                rec = records[published]
                rec['published_sha256'] = digest(updated_md)
                if 'publication links' not in rec['transformation']:
                    rec['transformation'] = (
                        'publication links' if rec['transformation'] == 'copy'
                        else rec['transformation'] + ', publication links'
                    )

    manifest['records'] = sorted(records.values(), key=lambda item: item['published'])
    manifest['latest_workflow_update'] = '2026-12-29'
    write_json(manifest_path, manifest)
    write_json(rewrite_path, rewrites)
    print(
        f'Exported {len(files)} workflow files; pruned {len(pruned_logs)} ignored historical .log manifest ghosts; '
        f'repaired {repaired_md} historical markdown files; total manifest records: {len(manifest["records"])}'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    arguments = parser.parse_args()
    main(Path(__file__).resolve().parents[2], arguments.checkout.resolve())
