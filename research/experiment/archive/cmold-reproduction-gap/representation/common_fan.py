"""Score archived raw and fan detectors in one verified fan coordinate system."""
from collections import defaultdict
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from compare import FOLDERS, Geometry, SOURCE, load_beam_tables, lookup, np, sha
from collect_training import HERE, WORK, KEYS, read, coco_delta_pp
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


class BoxGeometry:
    def __init__(self):
        self.metadata = {}
        self.cells = {}
        self.tables = load_beam_tables()

    def atlas(self, row):
        rec = row['recording']
        if rec not in self.metadata:
            folder = SOURCE / FOLDERS[row['labels_sonar'][0]] / rec
            with (folder / 'aris_frame_meta.csv').open() as stream:
                self.metadata[rec] = {int(v['FrameIndex']): v for v in csv.DictReader(stream)}
        meta = self.metadata[rec][int(row['sample_id'].rsplit('_', 1)[1])]
        params = {k: float(meta[k]) for k in ('SampleStartDelay', 'SamplePeriod', 'SoundSpeed')}
        params.update({k: int(meta[k]) for k in ('PingMode', 'SamplesPerBeam')})
        h, w = row['height'], row['width']
        key = (h, w, *params.values())
        if key in self.cells:
            return self.cells[key]
        geometry = Geometry(params, self.tables[w], 1000)
        assert (h, w) == (geometry.h, geometry.w)
        lut = lookup(geometry)
        ys, xs = np.nonzero(lut)
        ids = lut[ys, xs] - 1
        atlas = []
        for coords in (xs, ys):
            low = np.full(h*w, np.iinfo(np.int32).max, dtype=np.int32)
            high = np.full(h*w, -1, dtype=np.int32)
            np.minimum.at(low, ids, coords)
            np.maximum.at(high, ids, coords)
            atlas.extend([low.reshape(h, w), high.reshape(h, w)])
        self.cells[key] = atlas
        return atlas


def transform(box, atlas):
    x, y, w, h = box
    H, W = atlas[0].shape
    x0, x1 = max(0, ceil(x-.5)), min(W, ceil(x+w-.5))
    y0, y1 = max(0, ceil(y-.5)), min(H, ceil(y+h-.5))
    if x1 <= x0 or y1 <= y0:
        return None
    patches = [m[y0:y1, x0:x1] for m in atlas]
    left, right = int(patches[0].min()), int(patches[1].max())
    top, bottom = int(patches[2].min()), int(patches[3].max())
    if right < left:
        return None
    return [left, top, right-left+1, bottom-top+1]


def score(gt, rows):
    with redirect_stdout(StringIO()):
        ev = COCOeval(gt, gt.loadRes(rows), 'bbox')
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return dict(zip(KEYS, map(float, ev.stats), strict=True))

def common_fan_contrasts(observations):
    contrasts = {}
    for seed in (0, 1):
        a, c = (observations[f'{arm}-{seed}'] for arm in ('a', 'c'))
        contrasts[str(seed)] = {
            name: coco_delta_pp(c[name], a[name]) for name in ('native', 'raw_on_fan', 'fan')
        }
    return contrasts


def main():
    geometry = BoxGeometry()
    observations = {}
    archive = HERE / 'common-fan-predictions.zip'
    results = read(HERE / 'training-results.json')
    gt = {m: COCO(str(WORK / m / 'sonar-val-coco.json')) for m in ('raw', 'fan')}
    assert gt['raw'].imgs.keys() == gt['fan'].imgs.keys()
    rows = read(WORK / 'raw/sonar-val-dataset.json')
    refs = {m: {a['image_id']: a for a in g.anns.values()} for m, g in gt.items()}
    atlases = {}
    for row in rows:
        iid = row['coco_sonar_image_id']
        atlas = geometry.atlas(row)
        assert transform(refs['raw'][iid]['bbox'], atlas) == refs['fan'][iid]['bbox']
        assert refs['raw'][iid]['category_id'] == refs['fan'][iid]['category_id']
        atlases[iid] = atlas
    assert len(atlases) == 445
    with ZipFile(archive, 'w', ZIP_DEFLATED) as zipfile:
        for seed in (0, 1):
            for arm in ('a', 'c'):
                name = f'raw-{arm}-{seed}'
                path = WORK / name / 'monitor_val_actual_raw_epoch050/predictions.json'
                predictions = read(path)
                native = score(gt['raw'], predictions)
                assert max(abs(v-results['arms'][name]['pooled'][k]) for k, v in native.items()) < 1e-9
                projected = []
                for p in read(path):
                    bbox = transform(p['bbox'], atlases[p['image_id']])
                    if bbox:
                        projected.append(dict(p, bbox=bbox))
                zipfile.writestr(name+'.json', json.dumps(projected, allow_nan=False))
                transferred = score(gt['fan'], projected)
                fname = f'fan-{arm}-{seed}'
                fan = score(gt['fan'], read(WORK / fname / 'monitor_val_actual_raw_epoch050/predictions.json'))
                assert max(abs(v-results['arms'][fname]['pooled'][k]) for k, v in fan.items()) < 1e-9
                observations[f'{arm}-{seed}'] = dict(native=native, raw_on_fan=transferred, fan=fan,
                          raw_predictions=len(predictions), dropped=len(predictions)-len(projected))
    contrasts = common_fan_contrasts(observations)
    data = dict(arms=observations, delta_C_minus_A_pp=contrasts, verified_GT=len(atlases),
                archive_sha256=sha(archive), training_results_sha256=sha(HERE/'training-results.json'))
    (HERE/'common-fan-results.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
