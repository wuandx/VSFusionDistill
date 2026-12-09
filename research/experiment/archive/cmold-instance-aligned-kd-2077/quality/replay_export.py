"""Export the D-arm's actual training pairs and both grids for the quality-weighting replay.

Runs one forward pass per training image with the frozen camera teacher and the finished
D-0 student, using the same pairing rule as the D arm (camera ground-truth box, teacher
objectness >= .10, the sonar ground truth's SimOTA positives).  Writes numpy files only;
the statistics are computed by a separate script.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from mmengine.dataset import pseudo_collate
from mmengine.runner import Runner
from aodet.torch_load_compat import trusted_torch_load

from common import read, ROOT, template, train_spec
from objective import PaperHard
from kd_instance import camera_box_cells, instance_pairs, MINIMUM_OBJECTNESS
from rank_kd_runtime import flatten_rank_inputs

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
template('c')
dataset = Runner.build_dataloader(train_spec('c'), seed=0).dataset
assert len(dataset) == 2077
with trusted_torch_load():
    import verify_instance
    teacher = verify_instance.load_net(read(ROOT / 'camera/complete.json')).eval().requires_grad_(False)
    student = verify_instance.load_net(read(ROOT / 'd-0/complete.json')).eval().requires_grad_(False)
head = student.uncoupled_sonar_head
PaperHard.install(head)


class Recorder:
    def __init__(self, head):
        self.mask = None
        head.loss_obj.register_forward_pre_hook(self.remember)

    def remember(self, module, args):
        self.mask = args[1].reshape(-1, 8400).bool()


recorder = Recorder(head)
rows = read(ROOT / 'data/sonar-train.json')
camera_rows = {r['sample_id']: r for r in read(ROOT / 'data/camera-train.json')}
obj_t, cls_t, valid_t, priors = [], [], [], []
obj_s, cls_s, image, t_cell, s_cell, meta = [], [], [], [], [], []
with torch.no_grad():
    for start in range(0, len(dataset), 8):
        items = [dataset[i] for i in range(start, min(start + 8, len(dataset)))]
        batch = pseudo_collate(items)
        camera = batch['teacher_batch']
        packed = teacher.data_preprocessor(camera, training=False)
        samples = packed['data_samples']['camera']
        outs = teacher.camera_head(teacher.extract_camera_feat(packed['inputs']['camera']))
        grid = flatten_rank_inputs(teacher.camera_head, outs, samples)
        sonar_batch = dict(batch)
        sonar_batch.pop('teacher_batch')
        sonar_batch['img_camera'] = None
        packed_s = student.data_preprocessor(sonar_batch, training=False)
        student.loss(packed_s['inputs'], packed_s['data_samples'])   # only to make the head consume its targets
        mask = recorder.mask.clone()
        outputs = head(student.extract_sonar_feat(packed_s['inputs']['sonar']))
        sgrid = flatten_rank_inputs(head, outputs, packed_s['data_samples']['sonar'])
        boxes = [[b.tolist() for b in sample.gt_instances.bboxes] for sample in samples]
        positives = [mask[i].nonzero().flatten() for i in range(len(samples))]
        positives = [p[torch.argsort(sgrid[0][i, p].sigmoid(), descending=True, stable=True)]
                     for i, p in enumerate(positives)]
        pairs = instance_pairs(grid, boxes, positives)
        for i, (sample, pair) in enumerate(zip(samples, pairs)):
            k = pair['k']
            t_cell.extend(pair['teacher_cells'][:k].tolist())
            s_cell.extend(pair['student_cells'][:k].tolist())
            image.extend([start + i] * k)
            meta.append(dict(sample_id=sample.sample_id,
                             camera_label=int(sample.gt_instances.labels[0]),
                             sonar_label=int(rows[start + i]['labels_sonar'][0])))
        obj_t.append(grid[0].cpu().numpy()); cls_t.append(grid[1].cpu().numpy()); valid_t.append(grid[2].cpu().numpy())
        obj_s.append(sgrid[0].cpu().numpy()); cls_s.append(sgrid[1].cpu().numpy())
        if (start // 8) % 40 == 0:
            print('batch', start // 8, flush=True)
np.savez(OUT / 'teacher-grid.npz', obj=np.concatenate(obj_t), cls=np.concatenate(cls_t), valid=np.concatenate(valid_t))
np.savez(OUT / 'grid.npz', centers=(grid[3][:, :2] + .5 * grid[3][:, 2:]).cpu().numpy(), stride=grid[3][:, 2:].cpu().numpy())
np.savez(OUT / 'student.npz', obj=np.concatenate(obj_s), cls=np.concatenate(cls_s))
np.savez(OUT / 'pairs.npz', image=np.array(image), teacher_cell=np.array(t_cell), student_cell=np.array(s_cell))
(OUT / 'images.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
print('pairs', len(image), 'images', len(meta))
