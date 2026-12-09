"""Shared experiment paths, loader configuration and atomic evidence writing."""
import hashlib
import json
import os
from pathlib import Path

from mmengine.config import Config
from mmengine.utils import import_modules_from_strings
from mmdet.utils import register_all_modules

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('CMOLD_SOURCE', '/root/wzl/sonar-ap50-flyby'))
DATA = {'camera': SOURCE/'camera-teacher/data', 'sonar': SOURCE/'sonar-data'}
GT_SHA = '9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'
CORE_SHA = '79c059f9a1ad4bf2129ef7108a6d9ba301b6283bd1bc7fdf39dbd6992eb5802c'
MERGED_SHA = '0ca1f9941714229a2b60fcfc2415114ce9f17b5bc9e506a7f8e0ad14c9bfdb5f'

def read(path):
    return json.loads(path.read_bytes())

def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(f.read()).hexdigest()

def template(arm):
    parent = 'camera-teacher' if arm == 'camera' else 'seed-0/'+('c' if arm == 'c' else 'a')
    cfg = Config.fromfile(str(SOURCE/parent/'train/resolved_config.py'), import_custom_modules=False)
    if os.environ.get('CMOLD_COCO_S'):
        for key in ('sonar_backbone','sonar_neck'):
            module = cfg.model.get(key)
            if module and module.get('init_cfg'):
                module.init_cfg.checkpoint = os.environ['CMOLD_COCO_S']
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    return cfg

def train_spec(arm):
    cfg = template(arm)
    spec = cfg.train_dataloader
    side = 'camera' if arm == 'camera' else 'sonar'
    spec.dataset.ann_file = str(ROOT/'data'/f'{side}-train.json')
    if arm == 'c':
        spec.dataset.camera_dataset.ann_file = str(ROOT/'data/camera-train.json')
    spec.update(num_workers=2, persistent_workers=True, drop_last=False)
    return spec
