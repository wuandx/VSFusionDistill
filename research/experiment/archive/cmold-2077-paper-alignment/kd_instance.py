"""Instance-aligned knowledge distillation for the D/E arms of the 2077 protocol.

The C arm (rank KD) pairs the teacher's and the student's most confident cells, so a
student cell enters KD only when its own objectness already passes the threshold. The
D/E arms choose both sides from the frozen annotations of the sample instead:

* teacher side: cells of the camera grid whose centre lies inside a camera ground
  truth box and whose teacher objectness is at least MINIMUM_OBJECTNESS, best first;
* student side: the SimOTA positive cells of the sonar ground truth that the student
  produced in the same forward pass, best objectness first.

Both lists are truncated to K = min(n_teacher, n_student) and paired by rank. The
pairs are scored with the frozen C-arm response losses (objectness MSE and
temperature-2 classification KL, weights .5/.5, normalised per image by K).

Optionally every pair carries a weight (``InstanceAlignedKD(mode=...)``): the teacher's
maximum class probability on its own cell, alone ('conf') or multiplied by the IoU
between the cell's stride box and the camera ground truth box ('conf_iou'). The weights
of one image are scaled to sum to K before they replace the mean over its K pairs.

Evidence: ``<out>/kd-instance.jsonl`` gets one line per epoch, and the hook records on
every step which cells it scored.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from mmdet.structures.bbox import bbox_overlaps

from rank_kd_runtime import TEMPERATURE, flatten_rank_inputs
from sonar_2655_combinations_runtime import CombinationKD

MINIMUM_OBJECTNESS = .10


def camera_box_cells(priors, boxes):
    """Boolean mask over the flattened grid: cell centre inside one of ``boxes``.

    ``priors`` is the [N, 4] grid (centre, stride_w, stride_h) of one image; ``boxes``
    are that image's ground-truth boxes in the coordinates of the same canvas.
    """
    centers = priors[:, :2] + .5 * priors[:, 2:]
    keep = torch.zeros(centers.shape[0], dtype=torch.bool, device=centers.device)
    for box in boxes:
        keep |= ((centers[:, 0] > box[0]) & (centers[:, 1] > box[1])
                 & (centers[:, 0] < box[2]) & (centers[:, 1] < box[3]))
    return keep


def instance_pairs(teacher, camera_boxes, positives):
    """Select the teacher cells and pair them with the student positives, best first.

    ``teacher`` is the tuple from ``flatten_rank_inputs``; ``positives[i]`` is the
    1-D LongTensor of the student's SimOTA positive cells of image i.
    Returns one dict per image: k, teacher_candidates, student_candidates, cells, and
    the first camera ground truth box (the cell-IoU weight uses it).
    """
    t_obj, _, t_valid, t_priors, _ = teacher
    pairs = []
    for image in range(t_obj.shape[0]):
        inside = camera_box_cells(t_priors, camera_boxes[image])
        keep = inside & t_valid[image] & (t_obj[image].sigmoid() >= MINIMUM_OBJECTNESS)
        ranked = keep.nonzero(as_tuple=False).flatten()
        ranked = ranked[torch.argsort(t_obj[image][ranked].sigmoid(), descending=True, stable=True)]
        students = positives[image]
        k = min(ranked.numel(), students.numel())
        pairs.append(dict(k=k, teacher_candidates=ranked.numel(), student_candidates=students.numel(),
                          teacher_cells=ranked[:k], student_cells=students[:k],
                          box=camera_boxes[image][0] if camera_boxes[image] else None))
    return pairs


MODES = (None, 'conf', 'conf_iou')


def signal_weights(teacher, pairs, mode):
    """Per-pair weights before per-image normalisation.

    mode 'conf': the teacher's maximum class probability at temperature 1 on its own cell.
    mode 'conf_iou': that probability times the IoU between the cell's decoded box and
    the image's camera ground-truth box (the first box of that image).
    Returns a list aligned with ``pairs``: for image i a 1-D tensor of length
    ``pairs[i]['student_candidates']``; the first k entries belong to the pairs, the rest are 1.
    """
    if mode not in MODES:
        raise ValueError(f'unknown weight mode {mode!r}')
    t_cls, t_priors = teacher[1], teacher[3]
    weights = []
    for image, pair in enumerate(pairs):
        w = torch.ones(pair['student_candidates'], dtype=torch.float32, device=t_cls.device)
        k = pair['k']
        if k:
            cells = pair['teacher_cells']
            value = t_cls[image, cells].detach().float().softmax(-1).max(-1).values
            if mode == 'conf_iou':
                assert pair['box'] is not None, 'conf_iou needs a camera ground truth box'
                # A cell box is centred on the cell centre that camera_box_cells uses: prior + half a stride.
                # (The prior itself is the cell's top-left corner.)
                stride = t_priors[cells].float()[:, 2:]
                centre = t_priors[cells].float()[:, :2] + .5 * stride
                decoded = torch.cat([centre - .5 * stride, centre + .5 * stride], dim=-1)
                truth = torch.tensor(pair['box'], dtype=decoded.dtype, device=decoded.device)[None]
                value = value * bbox_overlaps(decoded, truth)[:, 0]
            w[:k] = value
        weights.append(w)
    return weights


def pair_weights(weights, pairs):
    """Raw and normalised pair weights of the images that have pairs.

    Only the first ``k = pairs[image]['k']`` entries of ``weights[image]`` are used. They
    are scaled by ``k / sum`` so that they sum to k. Returns ``(images, [(raw, scaled)])``.
    A sum that is not positive is an error and is not normalised.
    """
    assert len(weights) == len(pairs)
    images = [image for image, pair in enumerate(pairs) if pair['k'] > 0]
    raw = [weights[image][:pairs[image]['k']].float() for image in images]
    if not raw:
        return images, []
    totals = torch.stack([w.sum() for w in raw])
    if not bool((totals > 0).all()):
        raise ValueError('instance-aligned KD weights must have a positive sum on every paired image')
    return images, [(w, w * (pair['k'] / total))
                    for w, pair, total in zip(raw, [pairs[i] for i in images], totals)]


def instance_responses(student, teacher, camera_boxes, positives, weights=None):
    """Apply the frozen C-arm losses to the instance-aligned pairs of one batch.

    ``weights`` (default None: unweighted, the frozen C-arm losses) is aligned with
    ``positives``. Each image's pair weights are scaled to sum to its pair count k and
    replace the mean over its k pairs, so the loss keeps its scale. The result then also
    carries ``kd/weight_mean``, the batch mean over the images of the scaled pair weights
    (an image without pairs reads 1).
    """
    s_obj, s_cls = student[0], student[1]
    t_obj, t_cls = teacher[0], teacher[1]
    pairs = instance_pairs(teacher, camera_boxes, positives)
    scaled = {}
    if weights is not None:
        scaled = dict(zip(*pair_weights(weights, pairs)))
    obj, cls, counts = [], [], []
    for image, pair in enumerate(pairs):
        counts.append(pair['k'])
        if pair['k'] == 0:
            obj.append(s_obj.new_zeros(()))
            cls.append(s_obj.new_zeros(()))
            continue
        t_cells, s_cells = pair['teacher_cells'], pair['student_cells']
        t_o, t_c = t_obj[image, t_cells].detach(), t_cls[image, t_cells].detach()
        if weights is None:
            obj.append(.5 * (s_obj[image, s_cells].sigmoid() - t_o.sigmoid()).square().mean())
            cls.append(.5 * TEMPERATURE ** 2 * F.kl_div(
                F.log_softmax(s_cls[image, s_cells] / TEMPERATURE, dim=-1),
                F.softmax(t_c / TEMPERATURE, dim=-1), reduction='batchmean'))
            continue
        w, k = scaled[image][1], pair['k']
        obj.append((w * .5 * (s_obj[image, s_cells].sigmoid() - t_o.sigmoid()).square()).sum() / k)
        cls.append((w * .5 * TEMPERATURE ** 2 * F.kl_div(
            F.log_softmax(s_cls[image, s_cells] / TEMPERATURE, dim=-1),
            F.softmax(t_c / TEMPERATURE, dim=-1), reduction='none').sum(-1)).sum() / k)
    counts = torch.stack([torch.tensor(c, device=s_obj.device) for c in counts]).float()
    values = {
        'kd/loss_obj': torch.stack(obj).mean(),
        'kd/loss_cls': torch.stack(cls).mean(),
        'kd/mean_pairs': counts.mean(),
        'kd/active_fraction': (counts > 0).float().mean(),
        'kd/teacher_candidates': torch.stack([torch.tensor(p['teacher_candidates'], device=s_obj.device) for p in pairs]).float().mean(),
        'kd/student_candidates': torch.stack([torch.tensor(p['student_candidates'], device=s_obj.device) for p in pairs]).float().mean(),
    }
    if weights is not None:
        ones = s_obj.new_ones(())
        values['kd/weight_mean'] = torch.stack([scaled[i][1].mean() if i in scaled else ones for i in range(len(pairs))]).mean()
    return values


class InstanceAlignedKD(CombinationKD):
    """Rank KD whose pairs come from the frozen annotations instead of the student's own ranking.

    ``mode`` is None for unweighted pairs, 'conf' or 'conf_iou' for ``signal_weights``.
    """

    def __init__(self, teacher, out, mode=None):
        if mode not in MODES:
            raise ValueError(f'unknown weight mode {mode!r}')
        super().__init__(teacher, [], False)
        self.out = Path(out)
        self.mode = mode
        self.classes = []
        self.counts = []
        self.candidates = []
        self.weights = []
        self.seen = 0
        self.positives = None

    @torch.no_grad()
    def before_train_iter(self, runner, batch_idx, data_batch=None):
        ids = data_batch['sample_id']
        camera = data_batch.pop('teacher_batch')
        packed = self.teacher.data_preprocessor(camera, training=False)
        samples = packed['data_samples']['camera']
        # The E arm swaps the camera image for a donor; its id then travels with the batch.
        assert [sample.sample_id for sample in samples] == list(camera['sample_id'])
        head = self.teacher.camera_head
        outs = head(self.teacher.extract_camera_feat(packed['inputs']['camera']))
        teacher = flatten_rank_inputs(head, outs, samples)
        boxes = [[b.tolist() for b in sample.gt_instances.bboxes] for sample in samples]
        camera_labels = [int(sample.gt_instances.labels[0]) for sample in samples]
        sonar_labels = [int(sample.gt_instances.labels[0]) for sample in data_batch['data_samples_sonar']]
        if 'sample_id' in data_batch.get('teacher_batch', {}):
            assert [sample.sample_id for sample in samples] == list(data_batch['teacher_batch']['sample_id'])
        self.classes.append([c == s for c, s in zip(camera_labels, sonar_labels)])
        self.targets = (ids, boxes, camera_labels, sonar_labels, teacher)

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        self.targets = None

    def select(self, head, outputs, samples, diagnostic=False):
        """Return the full grid; instance-aligned pairs index it by original cell number."""
        student = flatten_rank_inputs(head, outputs, samples)
        if self.positives is not None:
            assert student[0].shape[0] == self.positives.shape[0]
            assert student[0].shape[1] == self.positives.shape[1] == 8400
        return student

    def branch_responses(self, student, targets):
        ids, boxes, camera_labels, sonar_labels, teacher = targets
        positives = self.positives
        self.positives = None
        assert positives is not None and len(positives) == len(ids)
        cells = [mask.nonzero(as_tuple=False).flatten() for mask in positives]
        cells = [c[torch.argsort(student[0][i, c].sigmoid(), descending=True, stable=True)]
                 for i, c in enumerate(cells)]
        pairs = instance_pairs(teacher, boxes, cells)
        weights = None if self.mode is None else signal_weights(teacher, pairs, self.mode)
        values = instance_responses(student, teacher, boxes, cells, weights)
        self.counts.append([p['k'] for p in pairs])
        self.candidates.append([p['teacher_candidates'] for p in pairs])
        # Per image: min, max and mean of the scaled pair weights, then the mean before
        # scaling. Images without pairs read 1, like every image of the unweighted mode.
        readings = {}
        if weights is not None:
            readings = dict(zip(*pair_weights(weights, pairs)))
        self.weights.append(torch.stack([
            torch.stack([readings[image][1].min(), readings[image][1].max(),
                         readings[image][1].mean(), readings[image][0].mean()]).float().cpu()
            if image in readings else torch.ones(4) for image in range(len(pairs))]))
        self.seen += len(ids)
        return values

    def after_train_epoch(self, runner):
        flat = [k for step in self.counts for k in step]
        agree = [a for step in self.classes for a in step]
        assert len(self.counts) == 260 and len(flat) == len(agree) == 2077 == self.seen, dict(
            steps=len(self.counts), seen=self.seen, images=len(flat), agreeing=len(agree))
        assert len(agree) == len(flat)
        rows = torch.cat(self.weights).tolist()
        assert len(rows) == len(flat)
        record = dict(epoch=runner.epoch + 1, pairs=int(sum(flat)), active=int(sum(k > 0 for k in flat)),
                      class_agreement=int(sum(agree)), class_disagreement=int(len(agree) - sum(agree)),
                      visits=int(self.seen), zero_pairs=int(sum(k == 0 for k in flat)),
                      teacher_candidates_mean=float(sum(self.candidates_flat()) / len(flat)),
                      teacher_candidates_min=int(min(self.candidates_flat())),
                      teacher_candidates_max=int(max(self.candidates_flat())),
                      weight_mode=self.mode, weight_mean=float(sum(r[2] for r in rows) / len(rows)),
                      raw_weight_mean=float(sum(r[3] for r in rows) / len(rows)))
        with (self.out / 'kd-instance.jsonl').open('a') as handle:
            print(json.dumps(record), file=handle)
        with (self.out / 'kd-instance-per-image.jsonl').open('a') as handle:
            for k, c, a, r in zip(flat, self.candidates_flat(), agree, rows):
                print(json.dumps(dict(epoch=runner.epoch + 1, k=int(k), teacher_candidates=int(c), class_agreement=bool(a),
                                      weight_min=r[0], weight_max=r[1], weight_mean=r[2], raw_weight_mean=r[3])), file=handle)
        self.counts.clear()
        self.seen = 0
        self.candidates.clear()
        self.classes.clear()
        self.weights.clear()
        self.classes.clear()
        self.weights.clear()

    def candidates_flat(self):
        return [c for step in self.candidates for c in step]

    def before_train(self, runner):
        model = runner.model
        original = model.loss

        def loss(batch_inputs, batch_data_samples):
            det, student = self.kd_detection(model, original, batch_inputs, batch_data_samples)
            camera_ids = self.targets[0]
            assert [s.sample_id for s in batch_data_samples['sonar']] == camera_ids
            det.update(self.branch_responses(student, self.targets))
            if not torch.isfinite(sum(det.values())):
                raise FloatingPointError('Nonfinite detection or KD loss before optimizer step')
            return det

        model.loss = loss
        self.install_positive_capture(model.uncoupled_sonar_head)

    def install_positive_capture(self, head):
        """Remember the positive mask the head consumed, straight from its own objectness loss."""
        def remember(module, args):
            _, target = args
            self.positives = target.reshape(-1, 8400).bool()
        handle = head.loss_obj.register_forward_pre_hook(remember)
        self.handles = [handle]
