"""Paper hard objective and per-epoch counts from the actual CMOLD loss."""
import json
import torch
import torch.nn.functional as F
from mmengine.hooks import Hook
from sonar_2655_combinations_runtime import CombinationKD

class PaperHard(Hook):
    priority = 'HIGH'

    @staticmethod
    def install(head):
        assert not head.use_l1 and head.loss_obj.reduction=='sum' and head.loss_cls.reduction=='sum'
        assert head.loss_bbox.reduction=='sum' and not torch.distributed.is_initialized()
        head.loss_bbox.mode, head.loss_bbox.loss_weight = 'linear', 1.
        native_assign = head._get_targets_single

        def assign(priors, cls, boxes, obj, gt, *args, **kwargs):
            result = list(native_assign(priors, cls, boxes, obj, gt, *args, **kwargs))
            # Every frozen frame has exactly one GT. Keep SimOTA's positive mask and
            # use the true category even when a matched box's IoU happens to be zero.
            assert len(gt.labels)==1
            result[1] = F.one_hot(gt.labels, num_classes=head.num_classes).to(cls).expand(result[1].shape)
            return tuple(result)
        head._get_targets_single = assign

        def normalize(module, args, total):
            _, target = args
            return total * (target.sum().clamp_min(1) / target.numel())
        head.loss_obj.register_forward_hook(normalize)

    def before_train(self, runner):
        self.install(runner.model.uncoupled_sonar_head)

class PairedKD(CombinationKD):
    def __init__(self, teacher, out):
        super().__init__(teacher,[],False,audit_targets=True)
        self.out=out
        self.counts=[]

    def branch_responses(self, student, targets):
        values=super().branch_responses(student,targets)
        k=torch.minimum(student[2],targets[0][2])
        self.counts.append(torch.stack([k.sum(),(k>0).sum(),torch.ones_like(k).sum()]).detach())
        return values

    def after_train_epoch(self,runner):
        super().after_train_epoch(runner)
        pairs,active,seen=torch.stack(self.counts).sum(0).tolist()
        assert len(self.counts)==260 and seen==2077
        with (self.out/'kd.jsonl').open('a') as f:
            print(json.dumps(dict(epoch=runner.epoch+1,pairs=pairs,active=active,visits=seen)),file=f)
        self.counts.clear()
