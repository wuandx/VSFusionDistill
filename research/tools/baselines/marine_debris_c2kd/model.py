"""YOLOX-S and instance-level distillation for paired marine litter views."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData
from mmdet.models import CSPDarknet, YOLOXHead, YOLOXPAFPN
from mmdet.models.task_modules.samplers import PseudoSampler


class IndexedSampler(PseudoSampler):
    """Keep the exact SimOTA indices used for detection on each temporary GT object."""
    def sample(self, assign_result, pred_instances, gt_instances, *args, **kwargs):
        result = super().sample(assign_result, pred_instances, gt_instances, *args, **kwargs)
        gt_instances.set_metainfo(dict(assignment=(result.pos_inds.detach(),
                                                   result.pos_assigned_gt_inds.detach())))
        return result


def average_instances(scores, gt, ids):
    result = {}
    if not len(gt):
        return result
    pos, owners = gt.metainfo["assignment"]
    for j, identity in enumerate(ids):
        if identity is None:
            continue
        indices = pos[owners == j]
        if indices.numel():
            result[identity] = (scores[indices].mean(0), gt.labels[j])
    return result


class LitterDetector(nn.Module):
    def __init__(self, classes, scale="s"):
        super().__init__()
        self.classes = tuple(classes)
        self.bf16 = False
        self.scale = scale
        depth, width, blocks = {"s":(.33,.5,1), "m":(.67,.75,2), "l":(1.,1.,3)}[scale]
        c = self.channels = int(256*width)
        self.backbone = CSPDarknet(deepen_factor=depth, widen_factor=width)
        self.neck = YOLOXPAFPN([c, 2*c, 4*c], c, num_csp_blocks=blocks)
        self.head = YOLOXHead(
            len(classes), c, feat_channels=c,
            train_cfg=ConfigDict(assigner=dict(type="SimOTAAssigner", center_radius=2.5)),
            test_cfg=ConfigDict(score_thr=0.01, nms=dict(type="nms", iou_threshold=0.65),
                                max_per_img=100))
        self.head.sampler = IndexedSampler()
        self.head.init_weights()

    def forward(self, images):
        return self.head(self.neck(self.backbone(images)))

    def detection(self, indexed_views, need_instances):
        device = next(self.parameters()).device
        images = torch.stack([v.image for _, v in indexed_views]).to(device)
        gts = [InstanceData(bboxes=v.boxes.to(device), labels=v.labels.to(device))
               for _, v in indexed_views]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.bf16):
            outputs = self(images)
        outputs = tuple([tensor.float() for tensor in level] for level in outputs)
        metas = [dict(img_shape=images.shape[-2:]) for _ in gts]
        losses = self.head.loss_by_feat(*outputs, gts, metas)
        instances = {}
        if need_instances:
            # Same level, row and column order as YOLOXHead.loss_by_feat.
            logits = torch.cat([x.flatten(2).transpose(1, 2) for x in outputs[0]], 1)
            for (i, view), gt, scores in zip(indexed_views, gts, logits):
                for key, item in average_instances(scores, gt, view.ids).items():
                    instances[i, key] = item
        return sum(losses.values()), instances

    @torch.no_grad()
    def predict(self, images, *, score_thr=None):
        """Input and output use the letterboxed canvas. No paired data required."""
        if self.training:
            raise RuntimeError("call eval() before predict")
        metas = [dict(img_shape=images.shape[-2:], scale_factor=(1., 1.)) for _ in images]
        cfg = self.head.test_cfg.copy()
        if getattr(self, "cpu_nms", False) and images.is_cuda:
            from mmcv.ops import nms
            def host_nms(boxes, scores, **kwargs):
                dets, keep = nms(boxes.cpu(), scores.cpu(), **kwargs)
                return dets.to(boxes.device), keep.to(boxes.device)
            cfg.nms = cfg.nms.copy()
            cfg.nms.type = host_nms
        if score_thr is not None:
            cfg.score_thr = score_thr
        results = self.head.predict_by_feat(*self(images), batch_img_metas=metas,
                                            cfg=cfg, with_nms=True)
        # MMDetection 3.3 YOLOXHead runs NMS but does not apply max_per_img.
        return [x[x.scores.argsort(descending=True)[:cfg.max_per_img]] for x in results]


@torch.no_grad()
def kendall(a, b):
    i, j = torch.triu_indices(a.size(1), a.size(1), offset=1, device=a.device)
    return ((a[:, i] - a[:, j]).sign() * (b[:, i] - b[:, j]).sign()).mean(1)


def receive(student, source, temperature):
    return temperature**2 * F.kl_div(
        (student / temperature).log_softmax(1),
        (source.detach() / temperature).softmax(1), reduction="none").sum(1)


def cross_loss(arm, s, v, labels, n_sonar, temperature=1., *, selected=None):
    if arm not in ("M1", "M3") or temperature <= 0:
        raise ValueError("invalid cross-loss configuration")
    if not len(s):
        return (s.sum() + v.sum()) * 0, 0
    if arm == "M1":
        return receive(s, v, temperature).sum() / max(n_sonar, 1), len(s)
    if s.size(1) < 3:
        raise ValueError("M3 needs at least three classes")
    if selected is None:
        selected = kendall(s, v) > 0
    other = ~F.one_hot(labels, num_classes=s.size(1)).bool()
    sn, vn = (x[other].reshape(len(s), -1) for x in (s, v))
    per_item = (receive(sn, vn, temperature) + receive(vn, sn, temperature)) / 2
    return (per_item * selected).sum() / max(n_sonar, 1), int(selected.sum())


def make_optimizer(student, teacher=None, lr=0.0025):
    groups = []
    for net, ratio in ((student, 1.), (teacher, 0.1)):
        if net is None:
            continue
        for decay in (True, False):
            params = [p for p in net.parameters() if (p.ndim > 1) == decay]
            groups.append(dict(params=params, lr=ratio*lr, peak_lr=ratio*lr,
                               weight_decay=5e-4 if decay else 0.))
    return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)


def schedule_lr(optimizer, step, total_steps):
    """Zero-based update number. Linear warm-up then cosine down to 5%."""
    if not 0 <= step < total_steps:
        raise ValueError("step must be in [0,total_steps)")
    warm = max(1, round(.05 * total_steps))
    if step < warm:
        factor = (step + 1) / warm
    else:
        phase = (step + 1 - warm) / (total_steps - warm)
        factor = .05 + .475 * (1 + math.cos(math.pi * phase))
    for group in optimizer.param_groups:
        group["lr"] = group["peak_lr"] * factor


def objective(arm, student, teacher, batch, progress, *, coverage=None):
    """One minibatch. Keep the teacher in M3's optimizer even during warm-up."""
    if arm not in ("A0", "M1", "M3") or not 0 <= progress <= 1 or not batch:
        raise ValueError("invalid arm, fractional progress or empty batch")
    if arm == "M3" and len(student.classes) < 3:
        raise ValueError("M3 needs at least three classes")
    if arm != "A0":
        if teacher is None or student is teacher or student.classes != teacher.classes:
            raise ValueError("need independent, class-aligned optical detector")
        joint = arm == "M3" and progress >= 0.1
        teacher.requires_grad_(joint).train(joint)
    student.train()
    ramp = min(1., max(0., (progress - .1) / .2)) if arm != "A0" else 0.
    n = sum(len(x.sonar.labels) for x in batch)
    sonar = [(i, x.sonar) for i, x in enumerate(batch)]
    det_s, s = student.detection(sonar, need_instances=ramp > 0)
    det_v = kd = det_s.new_zeros(())
    count = passed = 0
    if coverage is not None and ramp > 0:
        for sample in batch:
            for label in sample.sonar.labels.tolist():
                key = (sample.recording, student.classes[label])
                coverage.setdefault(key, [0, 0, 0])[0] += 1
    if arm != "A0" and progress >= .1:
        optical = [(i, x.optical) for i, x in enumerate(batch) if x.optical is not None]
        if optical:
            with torch.set_grad_enabled(joint):
                loss, v = teacher.detection(optical, need_instances=ramp > 0)
            if joint:
                det_v = loss
            keys = sorted(s.keys() & v.keys())
            count = len(keys)
            if keys:
                zs = torch.stack([s[k][0] for k in keys])
                zv = torch.stack([v[k][0] for k in keys])
                y = torch.stack([s[k][1] for k in keys])
                if not torch.equal(y, torch.stack([v[k][1] for k in keys])):
                    raise ValueError("paired labels disagree")
                selected = kendall(zs, zv) > 0 if arm == "M3" else None
                kd, passed = cross_loss(arm, zs, zv, y, n, selected=selected)
                if coverage is not None:
                    accepted = selected.tolist() if selected is not None else [True] * count
                    for (i, _), label, keep in zip(keys, y.tolist(), accepted, strict=True):
                        key = (batch[i].recording, student.classes[label])
                        coverage[key][1] += 1
                        coverage[key][2] += int(keep)
    total = det_s + det_v + .25 * ramp * kd
    return total, kd, dict(det_s=float(det_s.detach()), det_v=float(det_v.detach()),
                           sonar_objects=n, paired=count, passed=passed, ramp=ramp,
                           kd=float(kd.detach()), weighted_kd=float(kd.detach())*.25*ramp)
