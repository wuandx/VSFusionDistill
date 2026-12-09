import json, sys
from pathlib import Path
from types import SimpleNamespace
import torch
from mmengine.dataset import pseudo_collate
from mmengine.runner import Runner
from aodet.torch_load_compat import trusted_torch_load
from common import *
from objective import PaperHard
import kd_instance as K
from verify_instance import load_net, frozen_members

template('c')
ids = frozen_members()
dataset = Runner.build_dataloader(train_spec('c'), seed=0).dataset
index = {r['sample_id']: n for n, r in enumerate(dataset.data_list)}
batch = pseudo_collate([dataset[index[s]] for s in ids])
with trusted_torch_load():
    teacher = load_net(read(ROOT / 'camera/complete.json')).eval().requires_grad_(False)
    student = load_net(read(ROOT / 'finetune/complete.json')).train()
head = student.uncoupled_sonar_head
PaperHard.install(head)
kd = K.InstanceAlignedKD(teacher, Path('/tmp/kdi-probe'))
kd.before_train(SimpleNamespace(model=student))
for step in range(3):
    data = dict(batch, teacher_batch=batch['teacher_batch'])
    kd.before_train_iter(None, step, data_batch=data)
    packed = student.data_preprocessor(dict(batch, teacher_batch=batch['teacher_batch']), training=True)
    losses = student.loss(packed['inputs'], packed['data_samples'])
    flat = [k for s in kd.counts for k in s]
    print(step, 'counts', len(kd.counts), 'flat', len(flat), 'seen', kd.seen, 'classes', len(kd.classes),
          'agree', len([a for s in kd.classes for a in s]),
          'kd/mean_pairs', round(float(losses['kd/mean_pairs']), 3))
