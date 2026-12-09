"""Replay the resolved training loader and compare every packed tensor to the paired audit."""
import sys
import torch
from mmengine.runner import Runner
from common import *

name=sys.argv[1]
assert name in ('finetune','camera')
side='camera' if name=='camera' else 'sonar'
out=sorted((ROOT/name).glob('attempt-*'))[-1]
template(name)
cfg=Config.fromfile(out/'config.py',import_custom_modules=False)
audit={r['sample']:r[side] for r in read(ROOT/'loader-audit.json')}
checks=[]
loader=Runner.build_dataloader(cfg.train_dataloader,seed=0)
for batch in loader:
    for sample,ds in zip(batch['sample_id'],batch['data_samples_'+side],strict=True):
        row=audit[sample]
        assert ds.sample_id==sample and ds.coco_image_id==row['id']
        assert ds.gt_instances.labels.tolist()==[row['loaded_label']]
        assert torch.equal(ds.gt_instances.bboxes,torch.tensor([row['loaded_xyxy']]))
        checks.append(sample)
assert len(set(checks))==len(checks)==2077 and set(checks)==set(audit)
save(out/'loader-verified.json',dict(config_sha256=sha(out/'config.py'),audit_sha256=sha(ROOT/'loader-audit.json'),
    count=len(checks),side=side,steps=len(loader),visits=checks))
