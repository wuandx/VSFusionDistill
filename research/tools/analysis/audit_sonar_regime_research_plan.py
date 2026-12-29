"""Read-only train/val and saved-run audit; never opens test lists/COCO/images.

Writes only a new, dated audit JSON. No model imports or inference/training.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import statistics

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-sonar-regime-20261212'
SOURCE = SPLIT.parent / 'recording-pairs-6-2-2'
OUT = ROOT / 'experiment/archive/sonar-regime-plan-review-20261214'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()

def main():
    out = {'scope': 'train/val metadata, original saved metrics and prediction files only',
           'test_content_read': False, 'training_started': False, 'hashes': {}}
    lists = {role: (SPLIT / (role + '.txt')).read_text(encoding='utf-8').splitlines() for role in ('train', 'val')}
    lists = {r: [s.strip() for s in ss if s.strip()] for r, ss in lists.items()}
    index, anns = {}, {}
    for role in ('train', 'val'):
        for mod in ('camera', 'sonar'):
            path = SOURCE / f'{mod}_{role}_coco.json'
            coco = read(path)
            grouped = defaultdict(list)
            for a in coco['annotations']:
                grouped[a['image_id']].append(a)
            for im in coco['images']:
                index[mod, im['sample']] = im
                anns[mod, im['sample']] = grouped[im['id']]
    out['splits'] = {}
    for role, samples in lists.items():
        classes, recordings, sourcegroups, anncounts = Counter(), set(), set(), Counter()
        mismatches, fields = [], set()
        for s in samples:
            sim, cim = index['sonar', s], index['camera', s]
            sa, ca = anns['sonar', s], anns['camera', s]
            recordings.add(sim['recording'])
            sourcegroups.add(sim.get('source_group'))
            classes.update(a['category_id'] for a in sa)
            anncounts.update([(len(sa), len(ca))])
            fields.update(sim)
            if [a['category_id'] for a in sa] != [a['category_id'] for a in ca]:
                mismatches.append(s)
        out['splits'][role] = {'pairs': len(samples), 'class_counts': dict(classes),
            'recordings': sorted(recordings), 'source_groups': sorted(x for x in sourcegroups if x),
            'annotation_counts_sonar_camera': {str(k): v for k,v in anncounts.items()},
            'class_mismatches': mismatches, 'image_fields': sorted(fields)}
    out['overlap'] = {key: sorted(set(out['splits']['train'][key]) & set(out['splits']['val'][key])) for key in ('recordings', 'source_groups')}
    out['overlap']['samples'] = sorted(set(lists['train']) & set(lists['val']))
    # Hash only allowed metadata, checkpoints and saved validation predictions.
    for name in ('train.txt', 'val.txt', 'recordings.csv'):
        out['hashes'][str((SPLIT / name).relative_to(ROOT))] = sha(SPLIT / name)
    final = read(ROOT / 'runs/uxo-sonar-regime-kd-stage2/final-analysis.json')
    out['arms'], out['paired_recomputed'] = {}, {}
    for name in final['per_arm']:
        base = ROOT / 'runs/uxo-sonar-regime-kd-stage2' / name
        st = read(base / 'status.json')
        preds = read(base / 'val1531_d0_predictions.json')
        ck = sha(base / 'raw_epoch_9050steps.pth')
        out['arms'][name] = {'updates': st['updates'], 'deterministic': st['deterministic'],
            'seed': st['seed'], 'init_sha256': st['init_sha256'], 'checkpoint_hash_matches': ck == st['raw_sha256'],
            'predictions_sha256': sha(base / 'val1531_d0_predictions.json'), 'prediction_count': len(preds),
            'prediction_image_ids_valid': all(1 <= int(p['image_id']) <= len(lists['val']) for p in preds),
            'metrics': st['final_pooled'], 'final_analysis_AP50_matches_status': abs(st['final_pooled']['AP50']-final['per_arm'][name]['pooled_AP50']) < 1e-12}
    for arm in ('orig', 'zs'):
        out['paired_recomputed'][arm] = {}
        for metric, fk in [('AP50', 'pooled_AP50'), ('mAP', 'pooled_mAP'), ('AP75', 'pooled_AP75')]:
            ds = [100*(out['arms'][f'c1-{arm}-seed{s}']['metrics'][metric] - out['arms'][f'b0-sonar-seed{s}']['metrics'][metric]) for s in range(8)]
            mean, sd = statistics.mean(ds), statistics.stdev(ds)
            half = 2.3646242515927844 * sd / (8 ** .5)
            out['paired_recomputed'][arm][metric] = {'deltas_points': ds, 'mean_points': mean, 'sd_points': sd,
                'positive_seeds': sum(d > 0 for d in ds), 'ci95_points': [mean-half, mean+half],
                'source': 'status.json final_pooled; no new COCOeval'}
    out['teacher'] = read(ROOT / 'runs/uxo-sonar-regime-shift/tcam/status.json')
    tp = ROOT / 'runs/uxo-sonar-regime-shift/tcam/raw_epoch_9050steps.pth'
    out['teacher_checkpoint_sha256'] = sha(tp)
    cache = ROOT / 'runs/uxo-sonar-regime-kd/teacher-cache/tcam-ranked-train1445.pt'
    out['teacher_cache_sha256'] = sha(cache)
    out['caveats'] = ['One box per modality is a published pairing proxy, not an independently verified shared instance ID.',
        'No image bytes or test split members were opened.', 'No duplicate-image or timing verification was performed.',
        'Status values and saved-analysis consistency were independently recomputed; AP itself was not independently rerun.']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'audit.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'splits': out['splits'], 'overlap': out['overlap'], 'paired': out['paired_recomputed'],
        'checkpoint_matches': all(x['checkpoint_hash_matches'] for x in out['arms'].values()),
        'output': str(OUT / 'audit.json')}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
