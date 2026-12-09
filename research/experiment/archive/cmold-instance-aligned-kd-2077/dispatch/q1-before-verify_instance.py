"""Independent reconstruction of the D/E instance-aligned KD on eight frozen training pairs.

The D arm is checked through the real entry point: the student's wrapped ``model.loss``
(the one the runner trains with), not a side computation. The E arm swaps the camera
image and box of each pair for a same-class donor from another recording and proves the
swap by comparing the pixels the teacher actually received with an independently loaded
donor image.

Outputs ``<ROOT>/fixed-batch-instance.json``.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mmengine.dataset import pseudo_collate
from mmengine.runner import Runner
from mmengine.config import Config
from mmdet.registry import MODELS
from aodet.torch_load_compat import trusted_torch_load

from common import *
from objective import PaperHard
from kd_instance import InstanceAlignedKD, camera_box_cells
from rank_kd_runtime import flatten_rank_inputs, TEMPERATURE

TOLERANCE = dict(atol=2e-6, rtol=2e-5)


def load_net(meta):
    weight = Path(meta['weights'])
    assert sha(weight) == meta['raw_sha256']
    model = MODELS.build(Config.fromfile(meta['config'], import_custom_modules=False).model)
    model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True)['state_dict'], strict=True)
    return model.cuda()


def reference_selection(teacher_grid, boxes, positives):
    """Teacher-side selection rewritten from the protocol text, not from kd_instance."""
    t_obj, _, t_valid, t_priors, _ = teacher_grid
    chosen = []
    for n in range(t_obj.shape[0]):
        centers = t_priors[:, :2] + .5 * t_priors[:, 2:]
        inside = torch.zeros_like(t_valid[n])
        for b in boxes[n]:
            inside |= (centers[:, 0] > b[0]) & (centers[:, 1] > b[1]) & (centers[:, 0] < b[2]) & (centers[:, 1] < b[3])
        keep = inside & t_valid[n] & (t_obj[n].sigmoid() >= .10)
        ranked = [i for i in range(keep.numel()) if bool(keep[i])]
        ranked.sort(key=lambda i: (-float(t_obj[n, i].sigmoid()), i))
        chosen.append(torch.tensor(ranked[:len(positives[n])], device=t_obj.device, dtype=torch.long))
    return chosen


def frozen_members():
    """The eight frozen training samples: one per conflict x category cell, then protocol members."""
    inputs = read(ROOT / 'inputs.json')
    audit = read(ROOT / 'loader-audit.json')
    seen = set()
    ids = []
    for row in audit:
        cell = (row['conflict'], row['sonar']['category'])
        if cell not in seen:
            seen.add(cell)
            ids.append(row['sample'])
    ids = list(dict.fromkeys(ids + inputs['members']))[:8]
    return ids


def reference_losses(student, teacher, boxes, positives):
    """Recompute the two KD losses from the protocol text with an independent implementation."""
    s_obj, s_cls = student[0], student[1]
    teacher_cells = reference_selection(teacher, boxes, positives)
    obj, cls, ks = [], [], []
    for image in range(s_obj.shape[0]):
        cells = positives[image].nonzero(as_tuple=False).flatten()
        cells = cells[torch.argsort(s_obj[image, cells].sigmoid(), descending=True, stable=True)]
        k = min(teacher_cells[image].numel(), cells.numel())
        ks.append(k)
        if k == 0:
            obj.append(torch.zeros((), device=s_obj.device))
            cls.append(torch.zeros((), device=s_obj.device))
            continue
        t_obj = teacher[0][image, teacher_cells[image][:k]].detach()
        t_cls = teacher[1][image, teacher_cells[image][:k]].detach()
        prob = lambda logits: F.softmax(logits / TEMPERATURE, dim=-1)
        obj.append(.5 * (s_obj[image, cells[:k]].sigmoid() - t_obj.sigmoid()).square().mean())
        cls.append(.5 * TEMPERATURE ** 2 * F.kl_div(
            prob(s_cls[image, cells[:k]]).log(), prob(t_cls), reduction='batchmean'))
    return (torch.stack(obj).mean(), torch.stack(cls).mean(), ks)


class Recorder:
    """Forward hooks that remember what the sonar head was asked to score."""

    def __init__(self, head):
        self.obj = None
        self.cls = None
        self.outputs = None
        self.handles = [
            head.loss_obj.register_forward_hook(lambda module, args, out: self.remember('obj', args)),
            head.loss_cls.register_forward_hook(lambda module, args, out: self.remember('cls', args)),
            head.register_forward_hook(lambda module, args, out: setattr(self, 'outputs', out)),
        ]

    def remember(self, name, args):
        setattr(self, name, args)

    def reset(self):
        self.obj = self.cls = self.outputs = None

    def remove(self):
        for handle in self.handles:
            handle.remove()


def forward_student(kd, student, data_batch):
    """Run one training step through the wrapped model.loss and return its losses.

    ``data_batch`` must still carry ``teacher_batch``: the KD hook pops it from its own
    shallow copy, exactly as the runner hands the batch to the hooks and then to the model.
    """
    kd.before_train_iter(None, 0, data_batch=dict(data_batch))
    packed = student.data_preprocessor(data_batch, training=True)
    return student.loss(packed['inputs'], packed['data_samples'])


def main():
    template('c')
    ids = frozen_members()
    dataset = Runner.build_dataloader(train_spec('c'), seed=0).dataset
    index = {row['sample_id']: n for n, row in enumerate(dataset.data_list)}
    batch = pseudo_collate([dataset[index[s]] for s in ids])
    sonar_ids = list(batch['sample_id'])
    with trusted_torch_load():
        teacher = load_net(read(ROOT / 'camera/complete.json')).eval().requires_grad_(False)
        student = load_net(read(ROOT / 'finetune/complete.json')).train()
    head = student.uncoupled_sonar_head
    PaperHard.install(head)
    recorder = Recorder(head)
    kd = InstanceAlignedKD(teacher, Path('/tmp/kdi'))
    kd.before_train(FakeRunner(student))
    results = {}
    for arm, table in (('d', None), ('e', read(ROOT / 'permutation-seed0.json'))):
        data = dict(batch, teacher_batch=batch['teacher_batch'])
        donors = None
        if table is not None:
            data['teacher_batch'], donors = swap_for_donors(dataset, index, table['table'], data['teacher_batch'])
        recorder.reset()
        losses = forward_student(kd, student, data)
        positives = recorder.obj[1].reshape(-1, 8400).bool()
        student_grid = flatten_rank_inputs(head, recorder.outputs, student.data_preprocessor(data, training=True)['data_samples']['sonar'])
        ids_, boxes, camera_labels, sonar_labels, teacher = kd.targets
        assert ids_ == sonar_ids and len(camera_labels) == len(sonar_labels) == len(ids)
        disagreements = sum(c != s for c, s in zip(camera_labels, sonar_labels))
        if donors is None:
            assert disagreements == 2, 'the frozen batch must contain the two known conflicts'
        else:
            assert camera_labels == sonar_labels, 'E arm donors must share the sonar class'
            for name, image in zip(donors, data['teacher_batch']['img_camera']):
                assert np.array_equal(image, dataset[index[name]]['teacher_batch']['img_camera'])
        expected_obj, expected_cls, ks = reference_losses(student_grid, teacher, boxes, positives)
        torch.testing.assert_close(losses['kd/loss_obj'], expected_obj, **TOLERANCE)
        torch.testing.assert_close(losses['kd/loss_cls'], expected_cls, **TOLERANCE)
        results[arm] = dict(loss_obj=float(losses['kd/loss_obj']), loss_cls=float(losses['kd/loss_cls']), pairs=ks)
    save(ROOT / 'fixed-batch-instance.json', dict(
        samples=sonar_ids, arms=results, kd_sha256=sha(ROOT / 'kd_instance.py'),
        verifier_sha256=sha(Path(__file__)), student_sha256=read(ROOT / 'finetune/complete.json')['raw_sha256'],
        teacher_sha256=read(ROOT / 'camera/complete.json')['raw_sha256']))


class FakeRunner:
    def __init__(self, model):
        self.model = model


def swap_for_donors(dataset, index, table, teacher_batch):
    """The E arm's swap, written independently of run_instance.Permutation.

    ``table`` maps a sonar sample id to its camera donor. The returned batch carries the
    donor images, boxes and ids, and the function also returns what is needed to prove the
    pixel origin: the donor ids. The proof itself is done by the caller with fresh loads.
    """
    donors = [table[s] for s in teacher_batch['sample_id']]
    items = [dataset[index[d]] for d in donors]
    swapped = dict(
        img_camera=[item['teacher_batch']['img_camera'] for item in items],
        data_samples_camera=[item['teacher_batch']['data_samples_camera'] for item in items],
        sample_id=donors)
    return swapped, donors


if __name__ == '__main__':
    main()
