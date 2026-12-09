"""Verify the input data, tensors' source, runtime, and GPU without training."""
import shutil
import subprocess
from pathlib import Path

import torch
from mmengine.config import Config
from worker import base, EXPECTED_PARENT, ROOT


if __name__ == '__main__':
    source = base.SOURCE
    members = base.read(source/'freeze.json')['membership']
    assert len(set(members['train'])) == len(members['train']) == 2091
    assert len(set(members['val'])) == len(members['val']) == 725
    assert set(members['train']).isdisjoint(members['val'])
    ledgers, recs = {}, {}
    for side, data in [('camera',source/'camera-teacher/data'), ('sonar',source/'sonar-data')]:
        ledger = base.read(data/'files-sha256.json')
        ledgers[side] = base.sha(data/'files-sha256.json')
        for role, count in [('train',25), ('val',9)]:
            ann = data/f'{side}-{role}-dataset.json'
            assert base.sha(ann) == ledger[ann.name]
            rows = base.read(ann)
            assert [r['sample_id'] for r in rows] == members[role]
            grouped = sorted({r['sample_id'].rsplit('_',1)[0] for r in rows})
            assert len(grouped) == count and recs.setdefault(role, grouped) == grouped
            for row in rows:
                rel = row[f'fp_{side}']
                assert (data/rel).resolve().is_relative_to(data)
                assert base.sha(data/rel) == ledger[rel]
    assert set(recs['train']).isdisjoint(recs['val'])
    teacher = source/'camera-teacher/train'
    tid = base.sha(teacher/'raw_epoch_50.pth')
    assert tid == base.read(teacher/'status.json')['raw_sha256']
    configs = {}
    for seed in (0,1):
        for arm in ('a','c'):
            folder = source/f'seed-{seed}'/arm/'train'
            f = folder/'resolved_config.py'
            cfg = Config.fromfile(str(f),import_custom_modules=False)
            assert cfg.randomness.seed == seed and cfg.train_dataloader.batch_size == 8
            assert cfg.test_dataloader is None and cfg.load_from is None and base.read(folder/'status.json')['updates']==13100
            assert cfg.model.test_cfg.score_thr == .01 and cfg.model.test_cfg.nms.iou_threshold == .65
            configs[f'{arm}-{seed}'] = base.sha(f)
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and '5090' in props.name
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free,utilization.gpu',
                                   '--format=csv,noheader'],text=True).strip()
    free = shutil.disk_usage(ROOT).free
    assert free > 15*1024**3
    report = dict(samples={'train':2091,'val':725}, recordings=recs, split_sha256=base.sha(source/'freeze.json'),
                  ledgers=ledgers, teacher_sha256=tid, configs=configs, gpu=gpu, bytes_free=free,
                  processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory',
                                                     '--format=csv,noheader'], text=True).strip(),
                  original_worker_sha256=EXPECTED_PARENT, torch=torch.__version__, cuda=torch.version.cuda,
                  files={n:base.sha(ROOT/n) for n in ('worker.py','preflight.py','schedule_arms.py','run.sh','protocol.md')})
    base.save(ROOT/'preflight.json',report)
    print(gpu,'input ledgers, teacher and four parent configurations passed')
