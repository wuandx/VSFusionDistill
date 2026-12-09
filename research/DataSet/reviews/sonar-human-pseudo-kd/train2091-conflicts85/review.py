"""Render anonymized images for the frozen Core86 class-conflict review."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCHIVE = ROOT / 'experiment/archive'
OLD = ARCHIVE / 'sonar-human-pseudo-kd/train2091-core86'
RELEASE = OLD / 'random-review'
DATA = ROOT / 'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
PARENT = ROOT / 'runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json'
EVIDENCE = ARCHIVE / 'cmold-2077-paper-alignment/evidence'
PROTOCOL = EVIDENCE.parent / 'alignment-followup/protocol.md'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def get_rows():
    original = read(OLD / 'quality-ledger.json')['rows']
    release = read(RELEASE / 'quality-ledger.json')['rows']
    comparison = RELEASE / 'comparison.json'
    assert digest(comparison) == '8b14a33c28c947481b9c4728c909c235e822f621a642ba631bc970d0d50466c1'
    samples = sorted(read(comparison)['original_conflicts'])
    freeze = read(OLD / 'freeze.json')
    assert digest(PARENT) == freeze['split_sha256']
    parents = read(PARENT)['modalities']['camera']['train']
    cameras = {row['image']['sample']: row for row in parents}
    audit_path = EVIDENCE / 'loader-audit.json'
    members = read(EVIDENCE / 'inputs.json')
    assert digest(audit_path) == members['audit_sha256']
    assert digest(RELEASE / 'train-core-and-pseudo.coco.json') == members['merged_sha256']
    audit = {row['sample']: row for row in read(audit_path)}
    registry = read(DATA / 'recordings.json')
    assert len(samples) == 85 and set(samples) <= set(members['members'])
    assert set(samples).isdisjoint(members['val'])
    for index, sample in enumerate(samples, start=1):
        old, new, camera = original[sample], release[sample], cameras[sample]
        rec = camera['image']['recording']
        raw = freeze['rows'][sample]['sonar']
        assert rec in members['train_recordings'] and not registry[rec]['original_research_held_out']
        assert old['state'] == 'class_conflict' and new['state'] == 'accepted'
        assert new['bbox'] == old['bbox'] == audit[sample]['sonar']['bbox']
        assert new['cat'] == old['cat'] == audit[sample]['sonar']['category']
        assert old['registered_cat'] == camera['annotation']['category_id'] == audit[sample]['camera']['category']
        assert camera['annotation']['bbox'] == audit[sample]['camera']['bbox']
        paths = [raw['path'], camera['image']['file_name']]
        hashes = [raw['sha256'], camera['bytes']]
        assert hashes == [audit[sample][side]['sha256'] for side in ('sonar', 'camera')]
        for path, expected in zip(paths, hashes, strict=True):
            assert digest(DATA / path) == expected
        yield dict(review_id=f'Q{index:02d}', sample=sample, recording=rec, sonar_path=paths[0],
                   camera_path=paths[1], sonar_sha256=hashes[0], camera_sha256=hashes[1],
                   sonar_box=new['bbox'], camera_box=camera['annotation']['bbox'],
                   predicted_category=new['cat'], camera_category=old['registered_cat'],
                   score=new['score'], over_threshold=new['over_threshold'], legacy_box_iou=old['old_box_iou'])


def make_panels(row):
    camera = Image.open(DATA / row['camera_path']).convert('RGB')
    x, y, w, h = row['camera_box']
    camera = camera.crop((x - 16, y - 12, x + w + 16, y + h + 12))
    camera = ImageEnhance.Brightness(camera).enhance(1.30)
    sonar = Image.open(DATA / row['sonar_path']).convert('L')
    x, y, w, h = row['sonar_box']
    top = max(0, round(y - max(70, h * .65)))
    bottom = min(sonar.height, round(y + h + max(70, h * .65)))
    sonar = sonar.crop((0, top, sonar.width, bottom))
    sonar = ImageOps.autocontrast(sonar, cutoff=.4).convert('RGB')
    overlay = sonar.copy()
    ImageDraw.Draw(overlay).rectangle((x, y - top, x + w, y + h - top), outline='#80ffff', width=1)
    return camera, sonar, overlay


def render(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), 8):
        page = Image.new('RGB', (1440, 1040), '#17222a')
        draw = ImageDraw.Draw(page)
        for offset, row in enumerate(rows[start:start + 8]):
            col, line = offset % 4, offset // 4
            left, top = col * 360, line * 520
            draw.text((left + 12, top + 8), row['review_id'] + '   RGB', fill='white', font_size=19)
            for pic, x, y, w, h in zip(make_panels(row), (12, 12, 184), (34, 202, 202),
                                        (336, 164, 164), (139, 300, 300), strict=True):
                pic.thumbnail((w, h), Image.Resampling.BICUBIC)
                page.paste(pic, (left + x + (w - pic.width) // 2, top + y + (h - pic.height) // 2))
            draw.text((left + 12, top + 179), 'SONAR', fill='white', font_size=17)
            draw.text((left + 184, top + 179), 'SONAR + BOX', fill='white', font_size=17)
        page.save(output / f'qa-{start // 8 + 1:02d}.jpg', quality=92, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = list(get_rows())
    render(rows, args.output)
    print(len(rows), Counter((row['camera_category'], row['predicted_category']) for row in rows))


if __name__ == '__main__':
    main()
