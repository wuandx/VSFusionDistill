"""Verify a transferred polar2 dataset, shared weights, and actual paired training loader."""
from pathlib import Path

import torch
from mmengine.runner import Runner

from common import ROOT, read, save, sha, train_spec

DATA = ROOT / 'data'
VAL = ROOT / 'source/sonar-data'
INPUTS = ROOT / 'inputs'


def verify_sonar(role, directory, expected_members, polar, original=None):
    spec = directory / ('sonar-train.json' if role == 'train' else 'sonar-val-dataset.json')
    coco = directory / f'sonar-{role}-coco.json'
    ledger = directory / f'sonar-{role}-hashes.json'
    assert sha(spec) == polar['conversion'][role]['loader_sha256']
    assert sha(coco) == polar['render']['files'][f'sonar-{role}.coco.json']
    assert sha(ledger) == polar['render']['files'][ledger.name]
    rows = read(spec)
    counts = polar['loader_smoke']
    assert len(rows) == len(set(expected_members)) == counts[role]
    assert [r['sample_id'] for r in rows] == expected_members
    reference = read(coco)
    images = {im['id']: im for im in reference['images']}
    labels = {a['image_id']: a for a in reference['annotations']}
    hashes = {r['sample']: r for r in read(ledger)}
    assert len(images) == len(labels) == len(hashes) == len(rows)
    for r in rows:
        s, image_id = r['sample_id'], r['coco_sonar_image_id']
        im, lab, h = images[image_id], labels[image_id], hashes[s]
        file = directory / r['fp_sonar']
        assert r['fp_sonar'] == im['file_name'] and file.resolve().is_relative_to(directory)
        assert sha(file) == h['fan_sha256'] == r['source_image_sha256']
        assert (r['width'],r['height'],r['recording'],s) == (im['width'],im['height'],im['recording'],im['sample'])
        assert r['boxes_sonar'] == [lab['bbox']] and r['labels_sonar'] == [lab['category_id']-1]
        assert lab['area'] == lab['bbox'][2] * lab['bbox'][3]
        if original is not None:
            old = original[s]['sonar']
            assert old['sha256'] == h['raw_sha256'] and old['bbox'] == h['raw_box']
            assert old['category'] == lab['category_id']
    return rows, sha(spec), sha(coco)


def relocate_weights(kind):
    meta = read(INPUTS / f'{kind}.json')
    folder = ROOT / kind / 'shared'
    assert sha(folder / 'raw.pth') == meta['raw_sha256']
    assert sha(folder / 'config.py') == meta['config_sha256']
    meta.update(weights=str(folder / 'raw.pth'), config=str(folder / 'config.py'))
    save(ROOT / kind / 'complete.json',meta)
    return meta['raw_sha256']


def verify_camera(source, audit):
    path = DATA / 'camera-train.json'
    assert sha(path) == source['manifest_sha256']['camera']
    rows = read(path)
    assert [r['sample_id'] for r in rows] == source['members']
    for r in rows:
        old = audit[r['sample_id']]['camera']
        f = DATA / r['fp_camera']
        assert f.resolve().is_relative_to(DATA)
        assert sha(f) == old['sha256'] == r['source_image_sha256']
        assert r['coco_camera_image_id'] == old['id']
        assert r['boxes_camera'] == [old['bbox']] and r['labels_camera'] == [old['category'] - 1]
    return rows, sha(path)


def packed_boxes(row, side, sample):
    x,y,w,h = row['boxes_'+side][0]
    rw,rh = row['width'],row['height']
    scale = min(640 / rw,640 / rh)
    width,height = int(rw * scale + .5),int(rh * scale + .5)
    sx,sy = width/rw,height/rh
    assert sample.img_shape == (height,width)
    return torch.tensor([[x*sx,y*sy,x*sx+w*sx,y*sy+h*sy]],dtype=torch.float32)


def verify_loader(sonar, camera, audit):
    rows = {'sonar':{r['sample_id']:r for r in sonar},'camera':{r['sample_id']:r for r in camera}}
    loader = Runner.build_dataloader(train_spec('c'),seed=0)
    seen, conflicts = set(), []
    for batch in loader:
        for i,sample in enumerate(batch['sample_id']):
            assert sample not in seen and batch['teacher_batch']['sample_id'][i] == sample
            for side,view in [('sonar',batch),('camera',batch['teacher_batch'])]:
                row = rows[side][sample]
                ds = view[f'data_samples_{side}'][i]
                assert ds.sample_id == sample and ds.coco_image_id == row[f'coco_{side}_image_id']
                assert ds.gt_instances.labels.tolist() == row[f'labels_{side}']
                assert view[f'img_{side}'][i].shape == (3,640,640)
                torch.testing.assert_close(ds.gt_instances.bboxes,packed_boxes(row,side,ds),atol=1e-4,rtol=0)
            seen.add(sample)
            if audit[sample]['conflict']:
                assert rows['sonar'][sample]['labels_sonar'] != rows['camera'][sample]['labels_camera']
                conflicts.append(sample)
    assert len(loader) == 260 and seen == set(rows['sonar']) and len(conflicts) == 85
    return sorted(conflicts)


def main():
    assert '5090 D v2' in torch.cuda.get_device_name()
    torch.set_num_threads(3)
    raw = read(INPUTS / 'raw-inputs.json')
    polar = read(INPUTS / 'polar2-verification.json')
    assert polar['render']['input_sha256'] == sha(INPUTS / 'raw-inputs.json')
    assert polar['loader_smoke'] == polar['render']['counts'] == {'train':2077,'val':725}
    assert set(raw['members']).isdisjoint(raw['val'])
    assert set(raw['train_recordings']).isdisjoint(raw['val_recordings'])
    assert sha(ROOT / 'loader-audit.json') == raw['audit_sha256']
    audit = {r['sample']:r for r in read(ROOT / 'loader-audit.json')}

    sonar, train_sha, _ = verify_sonar('train',DATA,raw['members'],polar,audit)
    _, val_manifest_sha, val_gt_sha = verify_sonar('val',VAL,raw['val'],polar)
    camera, camera_sha = verify_camera(raw,audit)
    state = relocate_weights('finetune')
    teacher = relocate_weights('camera')
    assert state == '3655648ffc6ed4a9258e008e12f6c15f57ac7790d5cd16fbe03050298efac30e'
    assert teacher == '2e8e4aaa3329f06e821ce8bd29f7f7b92f1007f3e089ff6fc3fa59876a3ebdff'

    run_inputs = dict(raw, manifest_sha256={'sonar':train_sha,'camera':camera_sha},
                      val_sha256=val_gt_sha, polar2=True, val_manifest_sha256=val_manifest_sha,
                      raw_manifest_sha256=sha(INPUTS / 'raw-inputs.json'),teacher_sha256=teacher,
                      student_sha256=state, protocol_sha256=sha(ROOT / 'protocol.md'))
    inputs_file = ROOT / 'inputs.json'
    if inputs_file.exists():
        assert read(inputs_file) == run_inputs
    else:
        save(inputs_file,run_inputs)
    conflicts = verify_loader(sonar,camera,audit)
    result = dict(status='passed', train=2077, val=725, conflicts=len(conflicts), batches=260,
                  inputs_sha256=sha(inputs_file), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cuda=torch.version.cuda, conflict_ids=conflicts,
                  versions={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'runtime').glob('*.py'))},
                  protocol_sha256=sha(ROOT / 'protocol.md'))
    save(ROOT / 'input-preflight.json',result)
    print('Polar2 input verification passed: 2,077 Train, 725 Val, 85 class conflicts, paired loader',flush=True)


if __name__ == '__main__':
    main()
