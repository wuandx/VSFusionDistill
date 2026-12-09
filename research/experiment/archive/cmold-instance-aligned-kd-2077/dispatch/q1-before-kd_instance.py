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

Evidence: ``<out>/kd-instance.jsonl`` gets one line per epoch, and the hook records on
every step which cells it scored.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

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
    Returns one dict per image: k, teacher_candidates, student_candidates, cells.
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
                          teacher_cells=ranked[:k], student_cells=students[:k]))
    return pairs


def instance_responses(student, teacher, camera_boxes, positives):
    """Apply the frozen C-arm losses to the instance-aligned pairs of one batch."""
    s_obj, s_cls = student[0], student[1]
    t_obj, t_cls = teacher[0], teacher[1]
    pairs = instance_pairs(teacher, camera_boxes, positives)
    obj, cls, counts = [], [], []
    for image, pair in enumerate(pairs):
        counts.append(pair['k'])
        if pair['k'] == 0:
            obj.append(s_obj.new_zeros(()))
            cls.append(s_obj.new_zeros(()))
            continue
        t_cells, s_cells = pair['teacher_cells'], pair['student_cells']
        t_o, t_c = t_obj[image, t_cells].detach(), t_cls[image, t_cells].detach()
        obj.append(.5 * (s_obj[image, s_cells].sigmoid() - t_o.sigmoid()).square().mean())
        cls.append(.5 * TEMPERATURE ** 2 * F.kl_div(
            F.log_softmax(s_cls[image, s_cells] / TEMPERATURE, dim=-1),
            F.softmax(t_c / TEMPERATURE, dim=-1), reduction='batchmean'))
    counts = torch.stack([torch.tensor(c, device=s_obj.device) for c in counts]).float()
    return {
        'kd/loss_obj': torch.stack(obj).mean(),
        'kd/loss_cls': torch.stack(cls).mean(),
        'kd/mean_pairs': counts.mean(),
        'kd/active_fraction': (counts > 0).float().mean(),
        'kd/teacher_candidates': torch.stack([torch.tensor(p['teacher_candidates'], device=s_obj.device) for p in pairs]).float().mean(),
        'kd/student_candidates': torch.stack([torch.tensor(p['student_candidates'], device=s_obj.device) for p in pairs]).float().mean(),
    }


class InstanceAlignedKD(CombinationKD):
    """Rank KD whose pairs come from the frozen annotations instead of the student's own ranking."""

    def __init__(self, teacher, out):
        super().__init__(teacher, [], False)
        self.out = Path(out)
        self.classes = []
        self.counts = []
        self.candidates = []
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
        values = instance_responses(student, teacher, boxes, cells)
        pairs = instance_pairs(teacher, boxes, cells)
        self.counts.append([p['k'] for p in pairs])
        self.candidates.append([p['teacher_candidates'] for p in pairs])
        self.seen += len(ids)
        return values

    def after_train_epoch(self, runner):
        flat = [k for step in self.counts for k in step]
        agree = [a for step in self.classes for a in step]
        assert len(self.counts) == 260 and len(flat) == len(agree) == 2077 == self.seen, dict(
            steps=len(self.counts), seen=self.seen, images=len(flat), agreeing=len(agree))
        assert len(agree) == len(flat)
        record = dict(epoch=runner.epoch + 1, pairs=int(sum(flat)), active=int(sum(k > 0 for k in flat)),
                      class_agreement=int(sum(agree)), class_disagreement=int(len(agree) - sum(agree)),
                      visits=int(self.seen), zero_pairs=int(sum(k == 0 for k in flat)),
                      teacher_candidates_mean=float(sum(self.candidates_flat()) / len(flat)),
                      teacher_candidates_min=int(min(self.candidates_flat())),
                      teacher_candidates_max=int(max(self.candidates_flat())))
        with (self.out / 'kd-instance.jsonl').open('a') as handle:
            print(json.dumps(record), file=handle)
        with (self.out / 'kd-instance-per-image.jsonl').open('a') as handle:
            for k, c, a in zip(flat, self.candidates_flat(), agree):
                print(json.dumps(dict(epoch=runner.epoch + 1, k=int(k), teacher_candidates=int(c), class_agreement=bool(a))), file=handle)
        self.counts.clear()
        self.seen = 0
        self.candidates.clear()
        self.classes.clear()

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
