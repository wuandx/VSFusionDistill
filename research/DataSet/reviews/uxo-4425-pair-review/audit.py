"""Rebuild the local UXO review index from frozen metadata and development pixels."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import math
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
SCALE = ROOT / 'runs/sonar-teacher-cmold-2655/ap50-followup/scale'
SIDES = ('camera', 'sonar')
ROLES = ('train', 'val', 'test')


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def iou(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    intersection = max(0, min(x+w, X+W)-max(x, X)) * max(0, min(y+h, Y+H)-max(y, Y))
    return intersection / (w*h + W*H - intersection)


def inspect(job):
    path, view, size = job
    try:
        if digest(path.read_bytes()) != view['file_sha256']:
            return '文件指纹变化'
        with Image.open(path) as im:
            if im.size != tuple(size) or digest(im.tobytes()) != view['pixel_sha256']:
                return '解码尺寸或像素指纹变化'
    except (OSError, ValueError) as error:
        return str(error)


def main():
    records = read(DATA/'recordings.json')
    pairs = [json.loads(line) for line in (DATA/'pairs.jsonl').read_text(encoding='utf-8').splitlines()]
    rows = []
    problems = []
    tasks = []
    signatures = defaultdict(lambda: defaultdict(list))
    role_sources = defaultdict(Counter)
    lineages = defaultdict(Counter)
    flags = defaultdict(list)
    eligible = set()
    seen = set()
    for role in ROLES:
        members = [r for r in pairs if r['role'] == role]
        assert [r['sample'] for r in members] == (DATA/f'{role}.txt').read_text().splitlines()
        tables = {}
        for side in SIDES:
            raw = read(DATA/f'{side}_{role}_coco.json')
            imgs = {i['id']: i for i in raw['images']}
            assert len(imgs) == len(raw['images']) == len(members)
            anns = defaultdict(list)
            assert len({a['id'] for a in raw['annotations']}) == len(raw['annotations'])
            for a in raw['annotations']:
                assert a['image_id'] in imgs
                anns[a['image_id']].append(a)
            assert {c['id'] for c in raw['categories']} == {1,2,3}
            tables[side] = imgs, anns
        for r in members:
            sample, rec, image_id = r['sample'], r['recording'], r['image_id']
            assert sample not in seen and records[rec]['role'] == role
            seen.add(sample)
            dev = role != 'test' and records[rec]['original_research_held_out'] is False
            if dev:
                eligible.add(sample)
            role_sources[r['source_group']][role] += 1
            row = dict(id=sample, role=role, rec=rec, cat=r['category_id'], scene=r['scene'],
                       source=r['source_group'], frame=r['aris_frame'], dev=dev, views={}, flags=[])
            for side in SIDES:
                imgs, anns = tables[side]
                im, anno = imgs[image_id], anns[image_id]
                v = r[side]
                assert all(im[k] == r[k] for k in ('sample','scene','recording','source_group'))
                assert im['file_name'] == v['file_name']
                assert (DATA/v['file_name']).is_file(), v['file_name']
                assert len(anno) == 1 and anno[0]['category_id'] == r['category_id']
                a = anno[0]
                x,y,w,h = a['bbox']
                W,H = size = [im['width'], im['height']]
                assert all(math.isfinite(t) for t in (x,y,w,h)) and 0<=x<x+w<=W and 0<=y<y+h<=H
                assert math.isclose(a['area'], w*h, abs_tol=0.01)
                row['views'][side] = dict(path=v['file_name'], size=size, box=a['bbox'], lineage=v['annotation_lineage'])
                lineages[side][v['annotation_lineage']] += 1
                signatures[side][v['pixel_sha256']].append((sample,role))
                if dev:
                    tasks.append((sample,side,(DATA/v['file_name'], v, size)))
                    if min(x,y,W-x-w,H-y-h)<=1:
                        row['flags'].append(side+'-edge')
                        flags[side+'-edge'].append(sample)
            rows.append(row)
    duplicates = {}
    for side, hashes in signatures.items():
        duplicates[side] = [samples for samples in hashes.values() if len(samples)>1]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (sample,side,_), error in zip(tasks, pool.map(inspect,(t[2] for t in tasks))):
            if error:
                problems.append([sample,side,error])
    scale_meta = read(SCALE/'source-predictions.json')
    assert digest((DATA/'sonar_val_coco.json').read_bytes()) == read(SCALE/'results.json')['gt_sha256']
    val = {r['image_id']: row for r,row in zip([p for p in pairs if p['role']=='val'],
                                               [p for p in rows if p['role']=='val']) if row['dev']}
    assert len(val) == 725
    outcomes = {}
    for seed in (0,1):
        for arm in ('a','c'):
            key = f'seed-{seed}-{arm}-flip'
            path = SCALE/'predictions'/f'{key}.json'
            assert digest(path.read_bytes()) == scale_meta[key]['selected_sha256']
            for row in val.values():
                row.setdefault('pred', {})[key] = []
            for p in read(path):
                row = val[p['image_id']]
                row['pred'][key].append([p['category_id'],p['score'],*p['bbox']])
        counts = Counter()
        for row in val.values():
            hits = []
            for arm in ('a','c'):
                boxes = row['pred'][f'seed-{seed}-{arm}-flip']
                boxes.sort(key=lambda b: -b[1])
                hits.append(bool(boxes and boxes[0][0]==row['cat'] and iou(boxes[0][2:],row['views']['sonar']['box'])>=.75))
            counts[['neither','c','a','both'][int(hits[0])*2+int(hits[1])]] += 1
        outcomes[seed] = counts
    # Expose previously scored Test885 boxes in the manual viewer without rescoring them.
    archive = SCALE.parents[1]/'combinations/test885'
    freeze = read(archive/'freeze.json')['original_freeze']
    assert digest((DATA/'sonar_test_coco.json').read_bytes()) == freeze['coco_sha256']
    test_rows = {r['image_id']: row for r,row in zip([p for p in pairs if p['role']=='test'],
                                                      [p for p in rows if p['role']=='test'])}
    for seed in (0, 1):
        for arm in ('a', 'c'):
            key = f'seed-{seed}-{arm}-flip'
            folder = archive/f'seed-{seed}'/f'{arm}-flip'
            meta = read(folder/'completion.json')
            assert meta['test_gt_sha256'] == freeze['staged_gt_sha256']
            assert digest((folder/'predictions.json').read_bytes()) == meta['predictions_sha256']
            for row in test_rows.values():
                row.setdefault('pred', {})[key] = []
            for p in read(folder/'predictions.json'):
                test_rows[p['image_id']]['pred'][key].append([p['category_id'],p['score'],*p['bbox']])
            for row in test_rows.values():
                row['pred'][key].sort(key=lambda box: -box[1])
    selected_recs = {r['rec'] for r in rows}
    summary = dict(pairs=len(rows), recordings=len(selected_recs), inventory_recordings=len(records),
                   roles=Counter(r['role'] for r in rows),
                   decoded_images=len(tasks), decoded_problems=problems, audit_pairs=len(eligible),
                   pixel_duplicates=duplicates, source_counts=role_sources, annotation_lineages=lineages,
                   edge_samples=flags, top1_class_iou75=outcomes,
                   excluded_original_in_development={rec: [m['role'],m['selected_pairs']] for rec,m in records.items()
                                                     if m['role']!='test' and m['original_research_held_out']},
                   selected_inferred_recordings=[rec for rec in sorted(selected_recs) if records[rec]['source_inferred']])
    (OUT/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'pairs.js').write_text('const pairs = '+json.dumps(rows,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8')
    print(summary['pairs'], len(tasks), len(problems), outcomes)


if __name__ == '__main__':
    main()

