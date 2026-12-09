"""Compare horizontal motion of frozen RGB/raw/polar2 boxes within recordings."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PARENT = HERE.parent
REFERENCE = ROOT / 'runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json'
REGISTRY = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/recordings.json'
RAW_VAL = HERE.parents[1] / 'cmold-single-loss/factorial/val725-coco.json'
PAIRS = [('rgb', 'raw'), ('rgb', 'polar2'), ('raw','polar2')]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def quantile(values, p):
    vals = sorted(values)
    rank = (len(vals) - 1) * p
    lo = int(rank)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (rank - lo)


def ranks(values):
    lookup = {}
    at = 0
    for item, count in sorted(Counter(values).items()):
        lookup[item] = at + (count - 1) / 2
        at += count
    return [lookup[v] for v in values]


def spearman(a, b):
    aa, bb = ranks(a), ranks(b)
    ma, mb = mean(aa), mean(bb)
    da = [x - ma for x in aa]
    db = [x - mb for x in bb]
    den = sqrt(sum(x*x for x in da) * sum(x*x for x in db))
    return sum(x*y for x,y in zip(da,db,strict=True)) / den if den else None


def horizontal(box, width):
    x, _, w, _ = box
    center = (x + w/2)/width
    assert all(isfinite(v) for v in box) and 0 <= center <= 1
    return center


def coco_rows(source):
    coco = read(source)
    labels = {r['image_id']:r for r in coco['annotations']}
    result = {im['sample']:(im, labels[im['id']]) for im in coco['images']}
    assert len(labels) == len(result) == len(coco['annotations']) == len(coco['images'])
    return result


def collect(role, polar_path, verification, inputs, registry):
    manifest = read(REFERENCE)['modalities']
    camera = {r['image']['sample']:r for r in manifest['camera'][role]}
    source_raw = PARENT/'evidence/data/sonar-train.json'
    if role == 'train':
        assert digest(source_raw)==inputs['manifest_sha256']['sonar']
        raw = {r['sample_id']:r for r in read(source_raw)}
    else:
        assert digest(RAW_VAL)==inputs['val_sha256']
        raw = {s:dict(width=i['width'],boxes_sonar=[a['bbox']],recording=i['recording'])
               for s,(i,a) in coco_rows(RAW_VAL).items()}
    assert digest(polar_path)==verification['render']['files'][polar_path.name]
    polar = coco_rows(polar_path)
    ids = inputs['members' if role == 'train' else 'val']
    assert len(ids) == len(set(ids)) and set(ids) == set(raw) == set(polar) <= set(camera)
    grouped = defaultdict(list)
    for sample in ids:
        cam = camera[sample]
        raw_row = raw[sample]
        im,box = polar[sample]
        record = raw_row['recording']
        assert record == im['recording'] == cam['image']['recording']
        assert not registry[record]['original_research_held_out']
        grouped[record].append(dict(
            sample=sample, rgb=horizontal(cam['annotation']['bbox'],cam['image']['width']),
            raw=horizontal(raw_row['boxes_sonar'][0],raw_row['width']),
            polar2=horizontal(box['bbox'],im['width']),
        ))
    records = {}
    for record, rows in sorted(grouped.items()):
        values = {k:[r[k] for r in rows] for k in ('rgb','raw','polar2')}
        spans = {k:quantile(v,.90)-quantile(v,.10) for k,v in values.items()}
        comparisons = {}
        for a,b in PAIRS:
            rho = spearman(values[a],values[b])
            strong = 'unclear'
            if rho is not None and min(spans[a],spans[b]) >= .10 and abs(rho) >= .70:
                strong = 'opposite' if rho < 0 else 'same'
            comparisons[f'{a}-{b}'] = dict(rho=rho,direction=strong)
        sorted_rows = sorted(rows,key=lambda r:(r['rgb'],r['sample']))
        examples = [sorted_rows[round((len(rows)-1)*q)] for q in (.15,.85)]
        records[record] = dict(n=len(rows),scene=registry[record]['scene'],spans=spans,
                               comparisons=comparisons,example=examples)
    totals = {f'{a}-{b}':dict(Counter(r['comparisons'][f'{a}-{b}']['direction'] for r in records.values()))
              for a,b in PAIRS}
    return dict(pairs=len(ids),recordings=records,direction_counts=totals)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('polar',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    verification = read(PARENT/'alignment-followup/polar2-verification.json')
    inputs_path = PARENT/'evidence/inputs.json'
    assert digest(inputs_path) == verification['render']['input_sha256']
    inputs=read(inputs_path)
    registry=read(REGISTRY)
    result={role:collect(role,args.polar/f'sonar-{role}.coco.json',verification,inputs,registry)
            for role in ('train','val')}
    assert set(result['train']['recordings']).isdisjoint(result['val']['recordings'])
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    for role,summary in result.items():
        print(role,summary['pairs'],summary['direction_counts'])
        for rec,r in summary['recordings'].items():
            values = [x['rho'] for x in r['comparisons'].values()]
            print(rec,r['n'],[round(v,3) if v is not None else None for v in values],
                  [round(v,3) for v in r['spans'].values()],r['scene'])
            if role=='val':
                print('   ',r['example'])


if __name__ == '__main__':
    main()
