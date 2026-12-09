"""Select complementary Train2091 frames and render numbered review crops."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
SPLIT = ROOT / 'runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json'
CORE = HERE.parent / 'core96/assistant-review-v1/train2091-core86.coco.json'


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    payload = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f'Frozen content differs: {path}')
    path.write_bytes(payload)


def percentile(im, p):
    limit = (im.width * im.height - 1) * p
    running = 0
    for value, count in enumerate(im.histogram()):
        running += count
        if running > limit:
            return value
    raise ValueError('Empty crop')


def features(item):
    info, bbox = item['image'], item['annotation']['bbox']
    path = DATA / info['file_name']
    assert sha256(path.read_bytes()).hexdigest() == item['bytes']
    x, y, w, h = bbox
    with Image.open(path) as im:
        im = im.convert('L')
        patch = im.crop((int(x), int(y), round(x + w), round(y + h)))
        # Score is solely a sampling covariate, not an annotation.
        contrast = percentile(patch, .86) - percentile(patch, .42)
    return (int(info['sample'].rsplit('_', 1)[1]), (x + w / 2) / im.width,
            (y + h / 2) / im.height, (w * h / (im.width * im.height)) ** .5, contrast)


def select():
    split, core = load(SPLIT), load(CORE)
    assert sha256(SPLIT.read_bytes()).hexdigest() == core['train2091_freeze_sha256']
    train = split['modalities']['sonar']['train']
    protected = set(split['membership']['val']) | set(split['membership']['holdout'])
    val_recordings = {i['image']['recording'] for i in split['modalities']['sonar']['val']}
    assert len(train) == 2091 and val_recordings.isdisjoint(i['image']['recording'] for i in train)
    initial = {i['sample'] for i in core['images']}
    assert len(initial) == 86 and initial <= set(split['membership']['train'])
    groups = defaultdict(list)
    rows = {}
    for item in train:
        info = item['image']
        sample, rec = info['sample'], info['recording']
        assert sample not in protected
        groups[rec].append(sample)
        rows[sample] = dict(sample=sample, rec=rec, image=info,
                            old=item['annotation'], sha256=item['bytes'], features=features(item))
    selected = set(initial)
    added = []
    counts = Counter(rows[s]['rec'] for s in initial)
    for rec, members in groups.items():
        columns = list(zip(*(rows[s]['features'] for s in members)))
        for s in members:
            rows[s]['normalized'] = [(v - min(c)) / max(max(c) - min(c), 1e-6)
                                     for v, c in zip(rows[s]['features'], columns, strict=True)]
    for cat in (1, 2, 3):
        recs = [rec for rec, members in groups.items() if rows[members[0]]['old']['category_id'] == cat]
        assert all(all(rows[s]['old']['category_id'] == cat for s in groups[rec]) for rec in recs)
        add_count = 70 - sum(counts[rec] for rec in recs)
        for _ in range(add_count):
            rec = min(recs, key=lambda r: (counts[r], r))
            members = groups[rec]
            normalized = {s: rows[s]['normalized'] for s in members}
            refs = [normalized[s] for s in members if s in selected]

            def distance(sample):
                point = normalized[sample]
                return min(sum(weight * (x - y) ** 2 for weight, x, y in zip(
                    (2, 1, 1.5, 1, 1), point, ref, strict=True)) for ref in refs)

            sample = max((s for s in members if s not in selected), key=lambda s: (distance(s), s))
            added.append(sample)
            selected.add(sample)
            counts[rec] += 1
    assert len(selected) == 210 and len(added) == 124
    chosen = [rows[s] for s in sorted(added)]
    for idx, row in enumerate(chosen, 1):
        row['review_id'] = idx
    write(HERE / 'selection.json', dict(core_sha256=sha256(CORE.read_bytes()).hexdigest(),
                                       split_sha256=sha256(SPLIT.read_bytes()).hexdigest(), rows=chosen))
    return chosen


def preview(rows, directory, *, display=None):
    directory.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=12)
    blockw, blockh = 216, 240
    for first in range(0, len(rows), 12):
        sheet = Image.new('RGB', (blockw * 6, blockh * 2), '#18191d')
        draw = ImageDraw.Draw(sheet)
        for idx, row in enumerate(rows[first:first + 12]):
            bx, by = (idx % 6) * blockw, (idx // 6) * blockh
            info, bbox = row['image'], row['old']['bbox']
            with Image.open(DATA / info['file_name']) as im:
                im = im.convert('L')
            x, y, w, h = bbox
            left, top = max(0, int(x - .23 * w)), max(0, int(y - .23 * h))
            right, bottom = min(im.width, round(x + 1.23 * w)), min(im.height, round(y + 1.23 * h))
            crop = im.crop((left, top, right, bottom))
            if display is not None:
                crop = display(crop)
            crop = crop.resize((174, 178), Image.Resampling.BILINEAR)
            # Axes are percentages of the old annotation; 0 and 100 locate its edges.
            px, py = bx + 28, by + 38
            sheet.paste(crop, (px, py))
            to_x = lambda pct: px + (x + w * pct / 100 - left) * 174 / (right - left)
            to_y = lambda pct: py + (y + h * pct / 100 - top) * 178 / (bottom - top)
            draw.rectangle((to_x(0), to_y(0), to_x(100)-1, to_y(100)-1), outline='#70d3a0', width=1)
            for pct in (0, 25, 50, 75, 100):
                xx, yy = to_x(pct), to_y(pct)
                draw.text((xx, py - 3), str(pct), font=font, fill='white', anchor='mb')
                draw.line((xx, py, xx, py + 3), fill='white')
                draw.text((px - 4, yy), str(pct), font=font, fill='white', anchor='rm')
                draw.line((px, yy, px + 4, yy), fill='white')
            draw.text((bx + 8, by + 5), f"{row['review_id']:03d} {row['sample'][-11:]}", fill='#f2ca83', font=font)
        sheet.save(directory / f'{first + 1:03d}.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previews', type=Path)
    args = parser.parse_args()
    preview(select(), args.previews)
