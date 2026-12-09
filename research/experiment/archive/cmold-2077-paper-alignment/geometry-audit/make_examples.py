"""Draw the frozen Val725 pairs with their original horizontal axes."""
from argparse import ArgumentParser
from pathlib import Path

from PIL import Image, ImageDraw

from directions import HERE, PARENT, RAW_VAL, REFERENCE, REGISTRY, coco_rows, digest, read


RECORDINGS = [
    ('2023-09-20_171105', '100 lb aircraft bomb'),
    ('2023-09-21_120653', 'Incendiary grenade'),
]
MODALITIES = [('rgb', 'RGB camera'), ('raw', 'Raw sonar'), ('polar2', 'Polar2 sonar')]
PANEL_WIDTH, PANEL_HEIGHT = 310, 183
PAPER, INK, MUTED = '#f1f5f9', '#13253b', '#455870'
HIGHLIGHT, AXIS = '#fbd24f', '#147c87'


def open_verified(path, expected, dimensions):
    assert digest(path) == expected, path
    with Image.open(path) as image:
        assert image.size == dimensions, path
        return image.convert('RGB')


def write_panel(canvas, draw, image, box, crop, left, top, fraction):
    width, height = image.size
    y0, y1 = crop or (0, height)
    scale = min(PANEL_WIDTH / width, PANEL_HEIGHT / (y1 - y0))
    fitted = image.crop((0, y0, width, y1)).resize(
        (round(width * scale), round((y1 - y0) * scale)), Image.Resampling.LANCZOS,
    )
    x = left + (PANEL_WIDTH - fitted.width) // 2
    y = top + (PANEL_HEIGHT - fitted.height) // 2
    canvas.paste(fitted, (x, y))
    bx, by, bw, bh = box
    sx, sy = fitted.width / width, fitted.height / (y1 - y0)
    right = x + fitted.width - 1
    draw.rectangle(
        (x + round(bx * sx), y + round((by - y0) * sy),
         min(right, x + round((bx + bw) * sx)), y + round((by + bh - y0) * sy)),
        outline=HIGHLIGHT,
        width=2,
    )
    axis_y = top + PANEL_HEIGHT + 5
    center_x = x + round(fraction * (right - x))
    draw.line((x, axis_y, right, axis_y), fill=MUTED, width=1)
    draw.line((center_x, axis_y - 4, center_x, axis_y + 4), fill=AXIS, width=3)
    draw.text((center_x, axis_y + 9), f'{fraction:.1%}', fill=AXIS, anchor='mt', font_size=16)


def vertical_bounds(examples, mode):
    boxes = [images[mode][1] for _, images in examples]
    margin = max(b[3] for b in boxes) * 0.30
    height = examples[0][1][mode][0].height
    assert all(images[mode][0].height == height for _, images in examples)
    return max(0, round(min(b[1] for b in boxes) - margin)), min(
        height, round(max(b[1] + b[3] for b in boxes) + margin),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('polar_data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    verification = read(PARENT / 'alignment-followup/polar2-verification.json')['render']['files']
    assert digest(args.polar_data / 'sonar-val-hashes.json') == verification['sonar-val-hashes.json']
    assert digest(args.polar_data / 'sonar-val.coco.json') == verification['sonar-val.coco.json']
    polar = coco_rows(args.polar_data / 'sonar-val.coco.json')
    polar_hashes = {row['sample']: row for row in read(args.polar_data / 'sonar-val-hashes.json')}
    frozen = read(REFERENCE)['modalities']
    rgb, raw = [
        {row['image']['sample']: row for row in frozen[mode]['val']} for mode in ('camera', 'sonar')
    ]
    raw_eval = coco_rows(RAW_VAL)
    audit = read(HERE / 'results.json')['val']['recordings']

    canvas = Image.new('RGB', (988, 1085), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 20), 'Paired frames | target center across the image', fill=INK, font_size=28)
    draw.text(
        (24, 60), 'Val725. Yellow marks the frozen box. Teal marks its horizontal center.',
        fill=MUTED, font_size=16,
    )
    for index, (rec, name) in enumerate(RECORDINGS):
        top = 101 + index * 474
        draw.text((24, top), f'{rec}  /  {name}', fill=INK, font_size=19)
        examples = []
        for row in sorted(audit[rec]['example'], key=lambda row: row['sample']):
            sample = row['sample']
            images = {}
            for mode, frozen_row in [('rgb', rgb[sample]), ('raw', raw[sample])]:
                meta = frozen_row['image']
                image = open_verified(
                    REGISTRY.parent / meta['file_name'], frozen_row['bytes'], (meta['width'], meta['height']),
                )
                box = frozen_row['annotation']['bbox']
                if mode == 'raw':
                    assert box == raw_eval[sample][1]['bbox']
                    assert frozen_row['bytes'] == polar_hashes[sample]['raw_sha256']
                images[mode] = image, box
            meta, annotation = polar[sample]
            images['polar2'] = open_verified(
                args.polar_data / meta['file_name'], polar_hashes[sample]['fan_sha256'],
                (meta['width'], meta['height']),
            ), annotation['bbox']
            examples.append((row, images))
        crops = {mode: vertical_bounds(examples, mode) for mode in ('raw', 'polar2')}
        for col, (mode, label) in enumerate(MODALITIES):
            left = 20 + 320 * col
            draw.text((left + PANEL_WIDTH / 2, top + 29), label, fill=MUTED, anchor='mt', font_size=16)
            for n, (row, images) in enumerate(examples):
                y = top + 50 + n * 209
                write_panel(canvas, draw, *images[mode], crops.get(mode), left, y, row[mode])
                if col == 0:
                    draw.text((24, y + 5), f"#{row['sample'].rsplit('_', 1)[-1]}", fill='white', font_size=15)
    draw.text(
        (24, 1057), 'Sonar panels are cropped vertically for detail and retain their full width.',
        fill=MUTED, font_size=16,
    )
    canvas.save(args.output)


if __name__ == '__main__':
    main()
