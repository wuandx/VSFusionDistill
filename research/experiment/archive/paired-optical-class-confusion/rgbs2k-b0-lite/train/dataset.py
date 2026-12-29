"""Load the frozen RGBS2K COCO pair, with separate boxes in each sensor."""

from collections import defaultdict
from hashlib import blake2b
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from da_cmold_models import compute_physical_iqm_vec
from da_cmold_phase25 import TRAIN_P25_LEVELS, make_generic_noise_fail_bgr
from run_da_cmold_phase1 import (
    DQE_TARGETS, TRAIN_CAM_LEVELS, degrade_bgr, det_float, det_int, sample_weighted,
)


def read(path):
    return json.loads(Path(path).read_bytes())


def keep_batch(batch):
    return batch


class PairedFrames(torch.utils.data.Dataset):
    def __init__(self, data, image_root, split, arm, seed, training, donor_by_id=None):
        self.arm = arm
        self.seed = seed
        self.training = training
        self.donor_by_id = donor_by_id or {}
        self.epoch = 0
        self.images = {}
        self.labels = {}
        self.image_root = Path(image_root)
        modalities = ['camera', 'sonar'] if arm == 'lite' else [arm]
        for modality in modalities:
            coco = read(data / f'{modality}-{split}.json')
            cats = {r['id']: r['name'] for r in coco['categories']}
            assert sorted(cats) == list(range(1, 11))
            self.classes = cats
            index = {row['id']: row for row in coco['images']}
            assert len(index) == len(coco['images'])
            self.images[modality] = index
            grouped = defaultdict(list)
            for row in coco['annotations']:
                if row.get('iscrowd') or row.get('ignore'):
                    raise ValueError('Ignore annotations need an explicit frozen training rule')
                assert row['image_id'] in index and row['category_id'] in cats
                x, y, w, h = row['bbox']
                assert w > 0 and h > 0
                grouped[row['image_id']].append((x, y, x+w, y+h, row['category_id']-1))
            self.labels[modality] = grouped
        self.ids = sorted(index)
        if arm == 'lite':
            for i in self.ids:
                assert self.images['camera'][i]['sample'] == self.images['sonar'][i]['sample']
            assert self.images['camera'].keys() == self.images['sonar'].keys()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        result = {}
        for modality, images in self.images.items():
            source = self.donor_by_id.get(image_id, image_id) if modality == 'camera' else image_id
            meta = images[source]
            h, w = meta['height'], meta['width']
            ratio = min(640 / w, 640 / h)
            nh, nw = round(h*ratio), round(w*ratio)
            # Data staging losslessly caches only the INTER_LINEAR resized image.
            image_path = self.image_root / meta['file_name']
            img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(image_path)
            if img.shape[:2] == (h, w):
                img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            elif img.shape[:2] != (nh, nw):
                raise ValueError(f'Unknown geometry for {image_path}: {img.shape}')
            sid = meta['sample']
            level = 'd0'
            if modality == 'camera' and self.training:
                prefix = 'p25' if self.arm == 'lite' else 'cam-deg'
                policy = TRAIN_P25_LEVELS if self.arm == 'lite' else TRAIN_CAM_LEVELS
                level = sample_weighted(det_float(f'{prefix}-lvl:{self.seed}:{self.epoch}:{sid}'), policy)
                aug_seed = det_int(f'{prefix}-seed:{self.seed}:{self.epoch}:{sid}')
                if level == 'noise_fail':
                    img = make_generic_noise_fail_bgr(img, seed=aug_seed)
                else:
                    img = degrade_bgr(img, sid, level, aug_seed)
            if self.arm == 'lite' and modality == 'camera':
                iqm = compute_physical_iqm_vec(img) if level != 'dinf' else np.zeros(6, np.float32)
                result['iqm'] = torch.from_numpy(iqm)
                result['valid'] = level != 'dinf'
                result['dqe_target'] = DQE_TARGETS.get(level, 0.)
            arr = np.asarray(self.labels[modality][source], dtype=np.float32).reshape(-1, 5)
            boxes = arr[:, :4] * ratio
            if self.training:
                flip_tag = f'{modality}-horizontal:{self.seed}:{self.epoch}:{sid}'.encode()
                if blake2b(flip_tag, digest_size=8).digest()[0] < 128:
                    img = img[:, ::-1, :]
                    boxes[:, [0, 2]] = nw - boxes[:, [2, 0]]
            padded = np.full((640, 640, 3), 114, np.uint8)
            padded[:nh, :nw] = img
            result[modality] = torch.from_numpy(padded).permute(2, 0, 1)
            result[modality+'_meta'] = dict(img_shape=(nh,nw), ori_shape=(h,w),
                pad_shape=(640,640), scale_factor=(ratio,ratio), image_id=source, sample_id=sid)
            result[modality+'_boxes'] = torch.from_numpy(boxes)
            result[modality+'_labels'] = torch.from_numpy(arr[:, 4].astype('int64'))
        return result


def stack_inputs(batch, modality, device):
    return torch.stack([row[modality] for row in batch]).to(device=device, dtype=torch.float32)


def targets(batch, modality, device):
    from mmengine.structures import InstanceData
    return [InstanceData(bboxes=row[modality+'_boxes'].to(device),
                         labels=row[modality+'_labels'].to(device)) for row in batch]


def worker_init(_):
    cv2.setNumThreads(0)
