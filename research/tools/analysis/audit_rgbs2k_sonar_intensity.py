"""Compare linear uint8 and released brass sonar inputs on fixed training IDs."""

from argparse import ArgumentParser
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from prepare_scene_baselines import dump, sha
from recording_repartition_runtime import read


def run(args):
    freeze = read(args.freeze)
    assert not freeze['official_test_read']
    groups = defaultdict(list)
    for sample in freeze['membership']['train']:
        groups[freeze['candidates'][sample]['category']].append(sample)
    rows = {}
    with ZipFile(args.archive) as archive:
        for category, samples in sorted(groups.items()):
            for index in (len(samples) // 6, len(samples) // 2, 5 * len(samples) // 6):
                sample = samples[index]
                prefix = 'RGBS2K/SNR'
                raw_name = f'{prefix}/Imgs/{sample}_SNR.pgm'
                brass_name = f'{prefix}/Viss/{sample}_SNR.png'
                mask_name = f'{prefix}/Msks/{sample}_SNR.tiff'
                with Image.open(BytesIO(archive.read(raw_name))) as image:
                    raw = np.asarray(image)
                with Image.open(BytesIO(archive.read(brass_name))) as image:
                    brass = np.asarray(image.convert('RGB'), dtype=np.uint32)
                with Image.open(BytesIO(archive.read(mask_name))) as image:
                    mask = np.asarray(image)
                assert raw.shape == brass.shape[:2] == mask.shape
                assert raw.min() >= 0 and raw.max() <= 65535
                assert {int(i) for i in np.unique(mask)} == {0, category}

                linear = ((raw.astype(np.uint32) + 128) // 257).astype(np.uint8)
                nonzero = raw > 0
                target = (mask == category) & nonzero
                assert target.any()
                code = (brass[..., 0] << 16) | (brass[..., 1] << 8) | brass[..., 2]
                raw_levels = raw.ravel()
                minimum = np.full(65536, np.iinfo(np.uint32).max, dtype=np.uint32)
                maximum = np.zeros(65536, dtype=np.uint32)
                np.minimum.at(minimum, raw_levels, code.ravel())
                np.maximum.at(maximum, raw_levels, code.ravel())
                agrees = minimum[raw_levels] == maximum[raw_levels]
                rows[sample] = dict(category=category, shape=list(raw.shape), raw_max=int(raw.max()),
                                    raw_nonzero_pixels=int(nonzero.sum()), raw_positive_target_pixels=int(target.sum()),
                                    linear_target_quantized_to_zero=float(np.mean(linear[target] == 0)),
                                    linear_target_at_most_three=float(np.mean(linear[target] <= 3)),
                                    linear_nonzero_quantized_to_zero=float(np.mean(linear[nonzero] == 0)),
                                    linear_target_levels=int(np.unique(linear[target]).size),
                                    brass_target_colors=int(np.unique(code[target]).size),
                                    brass_pointwise_palette_fraction=float(agrees.mean()))
    keys = ('linear_target_quantized_to_zero', 'linear_target_at_most_three',
            'linear_nonzero_quantized_to_zero', 'linear_target_levels',
            'brass_target_colors', 'brass_pointwise_palette_fraction')
    dump(args.output, dict(training_freeze_sha256=sha(args.freeze), n=len(rows),
                           medians={key: float(np.median([r[key] for r in rows.values()])) for key in keys}, samples=rows))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('archive', 'freeze', 'output'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    run(parser.parse_args())
