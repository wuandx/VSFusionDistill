"""Prepare existing loader manifests and verify the completed polar2 dataset."""
import argparse
from collections import Counter
from pathlib import Path

from stage_polar2 import EVIDENCE, digest, read, save


def verify_role(folder, role, source, expected_members):
    coco = read(folder / f'sonar-{role}.coco.json')
    hashes = {r['sample']: r for r in read(folder / f'sonar-{role}-hashes.json')}
    images = {r['sample']: r for r in coco['images']}
    labels = {r['image_id']: r for r in coco['annotations']}
    rows = read(source)
    assert len(rows) == len(images) == len(labels) == len(hashes) == len(expected_members)
    assert set(images) == set(hashes) == set(expected_members) == {r['sample_id'] for r in rows}
    assert {r['file_name'] for r in images.values()} == {
        path.relative_to(folder).as_posix() for path in (folder / 'images' / role).glob('*.png')
    }

    converted = []
    for row in rows:
        sample = row['sample_id']
        im, ledger = images[sample], hashes[sample]
        ann = labels[im['id']]
        assert row['source_image_sha256'] == ledger['raw_sha256']
        assert row['boxes_sonar'] == [ledger['raw_box']]
        assert row['labels_sonar'] == [ann['category_id'] - 1]
        assert row['recording'] == im['recording'] and row['coco_sonar_image_id'] == im['id']
        converted.append(dict(row, fp_sonar=im['file_name'], width=im['width'], height=im['height'],
                              boxes_sonar=[ann['bbox']], source_image_sha256=ledger['fan_sha256']))
    path = folder / f'sonar-{role}-dataset.json'
    save(path, converted)
    areas = Counter('small' if a['area'] < 32**2 else 'medium' if a['area'] < 96**2 else 'large'
                    for a in labels.values())
    return dict(samples=len(converted), loader_sha256=digest(path), polar2_box_area_groups=dict(areas))


def loader_smoke(folder, config):
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.utils import register_all_modules
    import torch

    cfg = Config.fromfile(str(config), import_custom_modules=False)
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    sizes = {}
    for role in ('train', 'val'):
        cfg.train_dataloader.dataset.ann_file = str(folder / f'sonar-{role}-dataset.json')
        cfg.train_dataloader.update(num_workers=0, persistent_workers=False)
        cfg.train_dataloader.sampler.shuffle = False
        loader = Runner.build_dataloader(cfg.train_dataloader, seed=0)
        batch = next(iter(loader))
        assert len(batch['sample_id']) == 8
        for image, sample in zip(batch['img_sonar'], batch['data_samples_sonar'], strict=True):
            assert image.shape == (3, 640, 640)
            size = torch.as_tensor(sample.img_shape).flip(0).repeat(2)
            bounds = sample.gt_instances.bboxes
            assert len(bounds) == 1 and bool((bounds >= 0).all()) and bool((bounds <= size).all())
        sizes[role] = len(loader.dataset)
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('original', type=Path, help='WSL directory of the frozen raw A/C experiment')
    parser.add_argument('config', type=Path, help='Archived raw SceneSingleModalDataset training config')
    args = parser.parse_args()
    result = read(args.dataset / 'complete.json')
    frozen = read(EVIDENCE / 'inputs.json')
    assert not result['smoke'] and result['input_sha256'] == digest(EVIDENCE / 'inputs.json')
    for name, expected in result['files'].items():
        assert digest(args.dataset / name) == expected
    conversion = {}
    fields = {
        'train': ('data/sonar-train.json', 'members'),
        'val': ('source/sonar-data/sonar-val-dataset.json', 'val'),
    }
    for role, (path, member_key) in fields.items():
        conversion[role] = verify_role(args.dataset, role, args.original / path, frozen[member_key])
    sizes = loader_smoke(args.dataset, args.config)
    assert sizes == result['counts'] == {'train': 2077, 'val': 725}
    evidence = dict(dataset=str(args.dataset), render=result, conversion=conversion, loader_smoke=sizes)
    save(args.dataset / 'verification.json', evidence)
    print(read(args.dataset / 'verification.json'))


if __name__ == '__main__':
    main()
