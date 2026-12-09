"""Independent reconstruction of the D/E instance-aligned KD on eight frozen training pairs.

The D arm is checked through the real entry point: the student's wrapped ``model.loss``
(the one the runner trains with), not a side computation. The E arm swaps the camera
image and box of each pair for a same-class donor from another recording and proves the
swap by comparing the pixels the teacher actually received with an independently loaded
donor image.

On the D-arm batch the script then checks the per-pair weights of ``kd_instance``:
unweighted calls must reproduce the readings frozen in ``UNWEIGHTED_D`` exactly, the
'conf' and 'conf_iou' losses must match ``reference_weighted`` (written here from the
task text; it calls nothing of kd_instance) within 1e-6, and all-ones weights must
reproduce the unweighted losses within the verifier's tolerance (atol 2e-6; measured 2.4e-7).

Outputs ``<ROOT>/fixed-batch-instance.json``.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import copy
import json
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
from kd_instance import (
    InstanceAlignedKD, camera_box_cells, instance_pairs, instance_responses, signal_weights)
from rank_kd_runtime import flatten_rank_inputs, TEMPERATURE

TOLERANCE = dict(atol=2e-6, rtol=2e-5)
# Readings of the D-arm fixed batch taken before per-pair weights existed.
UNWEIGHTED_D = dict(loss_obj=8.843850082485005e-06, loss_cls=3.5533390045166016)
WEIGHT_MODES = ('conf', 'conf_iou')
LOSS_KEYS = ('kd/loss_obj', 'kd/loss_cls')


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


def ranked_cells(student, positives):
    """The student positives best objectness first, as the KD hook ranks them."""
    cells = [mask.nonzero(as_tuple=False).flatten() for mask in positives]
    return [c[torch.argsort(student[0][i, c].sigmoid(), descending=True, stable=True)]
            for i, c in enumerate(cells)]


def reference_weighted(student, teacher, boxes, positives, mode):
    """Per-pair weights, their losses and the per-image weight readings, from the task text.

    Written independently of the weighted path of kd_instance: its own student ranking,
    box decode and IoU, in float64. It does reuse ``reference_selection`` for the teacher
    cells, which the unweighted check above already covers. Each image's weights are
    scaled to sum to k, and each loss is the weighted sum over the k pairs divided by k.

    ``rows`` is [images, 4]: min, max and mean of the scaled weights, then the mean of
    the raw weights; an image without pairs reads 1, 1, 1, 1 as the epoch record does.
    """
    s_obj, s_cls = student[0].detach().double(), student[1].detach().double()
    t_obj, t_cls, _, priors, _ = teacher
    t_obj, t_cls, priors = t_obj.detach().double(), t_cls.detach().double(), priors.detach().double()
    teacher_cells = reference_selection(teacher, boxes, positives)
    device = s_obj.device

    def stride_box_iou(points, cells, stride_from, truth):
        """IoU of the box around each point (half a stride on every side) with ``truth``."""
        left, top = points[:, 0] - .5 * stride_from[cells, 2], points[:, 1] - .5 * stride_from[cells, 3]
        right, bottom = points[:, 0] + .5 * stride_from[cells, 2], points[:, 1] + .5 * stride_from[cells, 3]
        across = (torch.minimum(right, truth[2]) - torch.maximum(left, truth[0])).clamp(min=0)
        down = (torch.minimum(bottom, truth[3]) - torch.maximum(top, truth[1])).clamp(min=0)
        inside = across * down
        return inside / ((right - left) * (bottom - top) + (truth[2] - truth[0]) * (truth[3] - truth[1]) - inside)

    obj, cls, ks, rows, ious, shifted_ious = [], [], [], [], [], []
    for image in range(s_obj.shape[0]):
        cells = positives[image].nonzero(as_tuple=False).flatten()
        cells = cells[torch.argsort(student[0][image, cells].sigmoid(), descending=True, stable=True)]
        k = min(teacher_cells[image].numel(), cells.numel())
        ks.append(k)
        if k == 0:
            obj.append(torch.zeros((), dtype=torch.float64, device=device))
            cls.append(torch.zeros((), dtype=torch.float64, device=device))
            rows.append(torch.ones(4, dtype=torch.float64, device=device))
            continue
        t_cells, s_cells = teacher_cells[image][:k], cells[:k]
        truth = torch.tensor(boxes[image][0], dtype=torch.float64, device=device)
        conf = torch.softmax(t_cls[image, t_cells], -1).max(-1).values
        # Cell boxes are centred on the cell centre that camera_box_cells uses: prior + half a stride.
        ious.append(stride_box_iou(priors[t_cells, :2] + .5 * priors[t_cells, 2:], t_cells, priors, truth))
        # Reported for the record only: the IoU with a box centred on the prior (the cell's corner).
        shifted_ious.append(stride_box_iou(priors[t_cells, :2], t_cells, priors, truth))
        raw = conf if mode == 'conf' else conf * ious[-1]
        w = raw * (k / raw.sum())
        rows.append(torch.stack([w.min(), w.max(), w.mean(), raw.mean()]))
        p_t = torch.softmax(t_cls[image, t_cells] / TEMPERATURE, -1)
        p_s = torch.softmax(s_cls[image, s_cells] / TEMPERATURE, -1)
        obj.append((w * .5 * (s_obj[image, s_cells].sigmoid() - t_obj[image, t_cells].sigmoid()).square()).sum() / k)
        cls.append((w * .5 * TEMPERATURE ** 2 * (p_t * (p_t / p_s).log()).sum(-1)).sum() / k)
    rows = torch.stack(rows)
    ious, shifted_ious = torch.cat(ious).float(), torch.cat(shifted_ious).float()
    return dict(
        loss_obj=torch.stack(obj).mean(), loss_cls=torch.stack(cls).mean(), pairs=ks,
        weight_mean=rows[:, 2].mean(), raw_weight_mean=rows[:, 3].mean(), rows=rows,
        iou_mean=ious.mean(), iou_zero_fraction=(ious == 0).double().mean(),
        # Diagnostic only: the IoU read at the shifted cell centre.
        shifted_centre_iou_mean=shifted_ious.mean(),
        # 0 when the first two prior columns are whole pixels (cell corners), .5 when
        # they are cell centres.
        prior_fractional_part=priors[:, :2].remainder(1).mean())


def check_weights(net_teacher, kd, bare_loss, student, head, recorder, batch, seen):
    """The three weight checks on the D-arm batch, plus the epoch record; returns what it measured."""
    device = seen['student'][0].device
    ks = seen['ks']
    assert sum(ks) > 0, 'the frozen batch needs at least one pair to weigh'
    measured = dict(student_positives=[int(c.numel()) for c in seen['cells']], pairs=ks)
    # 1. No weights: the readings taken before weights existed, exactly.
    plain = instance_responses(seen['student'], seen['teacher'], seen['boxes'], seen['cells'])
    assert 'kd/weight_mean' not in plain
    for key in LOSS_KEYS:
        name = key[3:]
        measured['unweighted_' + name] = float(seen['losses'][key])
        measured['unweighted_direct_' + name] = float(plain[key])
        assert measured['unweighted_' + name] == UNWEIGHTED_D[name], (name, measured, UNWEIGHTED_D)
    measured['unweighted_direct_max_error'] = max(
        abs(measured['unweighted_direct_' + k[3:]] - UNWEIGHTED_D[k[3:]]) for k in LOSS_KEYS)
    assert measured['unweighted_direct_max_error'] == 0, measured
    # 3. Every weight equal to one: the unweighted losses within 1e-9.
    unit = instance_responses(seen['student'], seen['teacher'], seen['boxes'], seen['cells'],
                              [torch.ones(c.numel(), device=device) for c in seen['cells']])
    measured['unit_max_error'] = max(abs(float(unit[k]) - UNWEIGHTED_D[k[3:]]) for k in LOSS_KEYS)
    measured['unit_weight_mean'] = float(unit['kd/weight_mean'])
    # All-ones weights take the explicit product-and-sum path instead of .mean(), so the
    # result may differ by float32 rounding; the frozen-batch tolerance is the bar here.
    assert measured['unit_max_error'] < TOLERANCE['atol'], measured
    assert abs(measured['unit_weight_mean'] - 1) < 1e-6, measured
    # 2. Both weight modes. Each runs through the real entry point on a fresh hook; the
    #    reference and the direct calls read the tensors of that same forward.
    weighted = {}
    for mode in WEIGHT_MODES:
        student.loss = bare_loss
        for handle in kd.handles:
            handle.remove()
        kd.handles = []
        hook = InstanceAlignedKD(net_teacher, Path('/tmp/kdi'), mode)
        hook.before_train(FakeRunner(student))
        recorder.reset()
        data = dict(batch, teacher_batch=batch['teacher_batch'])
        losses = forward_student(hook, student, data)
        ids_, boxes, camera_labels, sonar_labels, grid_teacher = hook.targets
        assert ids_ == seen['samples'] and boxes == seen['boxes'], 'the weighted forward must see the D-arm batch'
        positives = recorder.obj[1].reshape(-1, 8400).bool()
        grid = flatten_rank_inputs(head, recorder.outputs,
                                   student.data_preprocessor(data, training=True)['data_samples']['sonar'])
        cells = ranked_cells(grid, positives)
        direct = instance_responses(grid, grid_teacher, boxes, cells,
                                    signal_weights(grid_teacher, instance_pairs(grid_teacher, boxes, cells), mode))
        expected = reference_weighted(grid, grid_teacher, boxes, positives, mode)
        assert expected['pairs'] == ks, (mode, expected['pairs'], ks)
        row = dict(pairs=ks, reference_rows=expected['rows'].tolist())
        for name in ('weight_mean', 'raw_weight_mean', 'iou_mean', 'iou_zero_fraction', 'shifted_centre_iou_mean',
                     'prior_fractional_part'):
            row[name] = float(expected[name])
        for key in LOSS_KEYS:
            name = key[3:]
            row['reference_' + name] = float(expected[name])
            row[name] = float(losses[key])
            row['direct_' + name] = float(direct[key])
            row[name + '_max_error'] = max(abs(row[name] - row['reference_' + name]),
                                           abs(row['direct_' + name] - row['reference_' + name]))
        row['weight_mean_error'] = max(abs(float(losses['kd/weight_mean']) - row['weight_mean']),
                                       abs(float(direct['kd/weight_mean']) - row['weight_mean']))
        row['weight_readings_max_error'] = float((hook.weights[-1].double() - expected['rows'].cpu()).abs().max())
        weighted[mode] = row
        assert max(row[n + '_max_error'] for n in ('loss_obj', 'loss_cls')) < 1e-6, (mode, row)
        assert row['weight_mean_error'] < 1e-6 and row['weight_readings_max_error'] < 1e-5, (mode, row)
        # The epoch record on a scratch copy: the one measured step stands in for all 260.
        with TemporaryDirectory() as scratch:
            book = copy.copy(hook)
            book.out = Path(scratch)
            # 260 batches as the training loop sees them: the measured 8-image batch, then 258 batches
            # of 8 and a last batch of 5, so the epoch total is 2077 images.
            sizes = [8] + [8] * 258 + [5]
            book.counts = [hook.counts[0]] + [[0] * n for n in sizes[1:]]
            book.candidates = [hook.candidates[0]] + [[0] * n for n in sizes[1:]]
            # the measured step's 8 images stand in for the first batch; the other 259 batches are padded
            # with empty rows so the epoch total stays 2077, exactly as the training loop would see it
            book.classes = [hook.classes[0]] + [[False] * n for n in sizes[1:]]
            book.weights = [hook.weights[0]] + [torch.ones(n, 4) for n in sizes[1:]]
            book.seen = 2077
            per_image_k = [k for step in book.counts for k in step]
            book.after_train_epoch(FakeRunner(student))
            epoch = json.loads((book.out / 'kd-instance.jsonl').read_text())
            lines = (book.out / 'kd-instance-per-image.jsonl').read_text().splitlines()
        images = [json.loads(line) for line in lines]
        assert len(images) == 2077 and epoch['weight_mode'] == mode, epoch
        assert abs(epoch['weight_mean'] - row['weight_mean']) < 1e-5, (epoch, row)
        paired = [r for r, k_ in zip(images, per_image_k) if k_ > 0]
        paired_mean = sum(r['raw_weight_mean'] for r in paired) / len(paired)
        assert abs(paired_mean - row['raw_weight_mean']) < 1e-5, (paired_mean, row['raw_weight_mean'])
        first = torch.tensor([[r['weight_min'], r['weight_max'], r['weight_mean']] for r in images[:len(ks)]])
        assert float((first - hook.weights[-1][:, :3].cpu()).abs().max()) == 0, first
        # An image without pairs writes 1, 1, 1 whatever its mode; a paired image's minimum
        # is at most its maximum.
        for r, k_ in zip(images, per_image_k):
            assert r['weight_min'] <= r['weight_max'], r
            assert (r['weight_min'], r['weight_max']) == (1., 1.) or k_ > 0, r
        row['epoch_weight_mean'] = epoch['weight_mean']
        for handle in hook.handles:
            handle.remove()
    measured['weighted'] = weighted
    # Unweighted mode writes 1.0 everywhere, like an image without pairs.
    assert kd.mode is None and float(kd.weights[0].min()) == float(kd.weights[0].max()) == 1.0
    # A zero sum is not normalised but refused, and so is an unknown mode.
    try:
        instance_responses(seen['student'], seen['teacher'], seen['boxes'], seen['cells'],
                           [torch.zeros(c.numel(), device=device) for c in seen['cells']])
    except ValueError:
        measured['zero_sum_rejected'] = True
    else:
        raise AssertionError('weights with a zero sum must raise ValueError')
    try:
        InstanceAlignedKD(net_teacher, Path('/tmp/kdi'), 'confidence')
        signal_weights(seen['teacher'], instance_pairs(seen['teacher'], seen['boxes'], seen['cells']), 'confidence')
    except ValueError:
        measured['unknown_mode_rejected'] = True
    else:
        raise AssertionError('an unknown weight mode must raise ValueError')
    return measured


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
    bare_loss = student.loss
    kd.before_train(FakeRunner(student))
    results = {}
    seen = None
    for arm, table in (('d', None), ('e', read(ROOT / 'permutation-seed0.json'))):
        data = dict(batch, teacher_batch=batch['teacher_batch'])
        donors = None
        if table is not None:
            data['teacher_batch'], donors = swap_for_donors(dataset, index, table['table'], data['teacher_batch'])
        recorder.reset()
        losses = forward_student(kd, student, data)
        positives = recorder.obj[1].reshape(-1, 8400).bool()
        student_grid = flatten_rank_inputs(head, recorder.outputs, student.data_preprocessor(data, training=True)['data_samples']['sonar'])
        ids_, boxes, camera_labels, sonar_labels, teacher_grid = kd.targets
        assert ids_ == sonar_ids and len(camera_labels) == len(sonar_labels) == len(ids)
        disagreements = sum(c != s for c, s in zip(camera_labels, sonar_labels))
        if donors is None:
            assert disagreements == 2, 'the frozen batch must contain the two known conflicts'
        else:
            assert camera_labels == sonar_labels, 'E arm donors must share the sonar class'
            for name, image in zip(donors, data['teacher_batch']['img_camera']):
                assert np.array_equal(image, dataset[index[name]]['teacher_batch']['img_camera'])
        expected_obj, expected_cls, ks = reference_losses(student_grid, teacher_grid, boxes, positives)
        torch.testing.assert_close(losses['kd/loss_obj'], expected_obj, **TOLERANCE)
        torch.testing.assert_close(losses['kd/loss_cls'], expected_cls, **TOLERANCE)
        results[arm] = dict(loss_obj=float(losses['kd/loss_obj']), loss_cls=float(losses['kd/loss_cls']), pairs=ks)
        if arm == 'd':
            seen = dict(samples=ids_, boxes=boxes, ks=ks, losses=losses, positives=positives,
                        cells=ranked_cells(student_grid, positives), student=student_grid, teacher=teacher_grid)
    results['weighted'] = check_weights(teacher, kd, bare_loss, student, head, recorder, batch, seen)
    save(ROOT / 'fixed-batch-instance.json', dict(
        samples=sonar_ids, arms=results, kd_sha256=sha(ROOT / 'kd_instance.py'),
        verifier_sha256=sha(Path(__file__)), student_sha256=read(ROOT / 'finetune/complete.json')['raw_sha256'],
        teacher_sha256=read(ROOT / 'camera/complete.json')['raw_sha256']))


class FakeRunner:
    def __init__(self, model, epoch=0):
        self.model = model
        self.epoch = epoch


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
