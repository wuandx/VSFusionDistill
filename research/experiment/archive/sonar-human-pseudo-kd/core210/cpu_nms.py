"""Load the MMCV CPU NMS rule on hosts with the Python-only MMCV wheel."""
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from sys import modules
from types import ModuleType

import numpy as np
import torch


def nms_cpu(bboxes, scores, iou_threshold, offset):
    """Match MMCV 2.1.0 CPU sorting, offset, and strict-IoU suppression."""
    if bboxes.is_cuda or scores.is_cuda:
        raise RuntimeError('Core210 MMCV fallback implements CPU NMS only')
    if bboxes.dtype != torch.float32 or scores.dtype != torch.float32:
        raise ValueError('Core210 MMCV fallback requires float32')
    order = scores.sort(descending=True).indices.numpy()
    x1, y1, x2, y2 = bboxes.detach().numpy().T
    area = (x2 - x1 + offset) * (y2 - y1 + offset)
    keep = []
    while order.size:
        i, remaining = order[0], order[1:]
        keep.append(i)
        w = np.maximum(0, np.minimum(x2[i], x2[remaining]) - np.maximum(x1[i], x1[remaining]) + offset)
        h = np.maximum(0, np.minimum(y2[i], y2[remaining]) - np.maximum(y1[i], y1[remaining]) + offset)
        overlap = w * h
        with np.errstate(divide='ignore', invalid='ignore'):
            suppressed = overlap / (area[i] + area[remaining] - overlap) > np.float32(iou_threshold)
        order = remaining[~suppressed]
    return torch.tensor(keep, dtype=torch.int64)


def install():
    if find_spec('mmcv._ext') is not None:
        return 'mmcv compiled NMS'
    extension = ModuleType('mmcv._ext')
    extension.__spec__ = ModuleSpec('mmcv._ext', loader=None)
    extension.__file__ = __file__
    extension.nms = nms_cpu

    def unavailable(name):
        if name.startswith('__'):
            raise AttributeError(name)

        def fail(*args, **kwargs):
            raise NotImplementedError(f'Compiled MMCV operation {name} is unavailable for Core210')

        return fail

    extension.__getattr__ = unavailable
    modules['mmcv._ext'] = extension
    return 'MMCV 2.1.0 CPU NMS rule, PyTorch/NumPy fallback'
