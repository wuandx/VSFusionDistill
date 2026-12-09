"""Local-only WSL trial. Fixed epoch; fresh attempt on retry; no held-out sample lookup."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys

from prepare import DATA, HERE, ROOT, read
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.hooks import Hook
from mmengine.utils import import_modules_from_strings
from mmdet.utils import register_all_modules
from mmdet.registry import MODELS
from scene_baseline_runtime import identified_state, equal_state
from aodet.torch_load_compat import trusted_torch_load
from rank_kd_runtime import RankKDHook, cmold_responses
from aodet.cuda_compat import install_nms_cpu_fallback

WORK=Path.home()/'workspace/data/sonar-human-pseudo-kd'
BASE=Path.home()/'workspace/data/cmold-gap-raw-fan-384'
F=read(HERE/'freeze.json')
assert F['protocol']==hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest()
assert '5060 Ti' in torch.cuda.get_device_name()
torch.set_num_threads(4)
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def stage(folder,side,role,samples,labels=None,hidden=False):
    directory=folder/side
    directory.mkdir(parents=True,exist_ok=True)
    rows=[]
    for s in samples:
        f=F['rows'][s];v=f[side];src=DATA/v['path']
        dest=directory/src.name
        if not dest.exists(): shutil.copyfile(src,dest)
        assert sha(dest)==v['sha256']
        box,cat=([0,0,1,1],1) if hidden else (labels[s] if labels is not None else (v['box'],f['cat']))
        row=dict(sample_id=s,recording=f['rec'],role=role,scene_id=f['scene'],width=v['size'][0],height=v['size'][1],
                 fp_camera=None,fp_sonar=None,boxes_camera=[],boxes_sonar=[],labels_camera=[],labels_sonar=[],deg_level='d0',deg_seed=0)
        row.update({f'fp_{side}':str(dest.relative_to(folder)),f'boxes_{side}':[box],f'labels_{side}':[cat-1],f'coco_{side}_image_id':f['image_id']})
        rows.append(row)
    path=folder/f'{side}-{role}-dataset.json';save(path,rows)
    return str(path)
def template(arm):
    if arm=='camera':
        path=ROOT/'runs/camera-teacher-train2655-val885/train/resolved_config.py'
    else:
        path=BASE/f"raw-{'c' if arm=='c' else 'a'}-0/resolved_config.py"
    return Config.fromfile(str(path),import_custom_modules=False)
def predict(model,spec,ids,side):
    loader=Runner.build_dataloader(spec,seed=0)
    seen=[];boxes=[]
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            branch='camera' if side=='camera' else 'sonar_uncoupled'
            for ds in model.test_step(batch)[branch]:
                image_id=int(ds.metainfo['coco_image_id']);seen.append(image_id)
                pred=ds.pred_instances.cpu()
                for b,score,cat in zip(pred.bboxes.tolist(),pred.scores.tolist(),pred.labels.tolist()):
                    boxes.append(dict(image_id=image_id,bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],score=score,category_id=cat+1))
    assert seen==[F['rows'][s]['image_id'] for s in ids]
    return boxes
class Audit(Hook):
    def __init__(self,out):
        self.out=out;self.order=hashlib.sha256()
    def before_train_iter(self,runner,batch_idx,data_batch=None):
        if runner.iter==0:
            h=hashlib.sha256()
            for k,v in runner.model.state_dict().items():
                h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
            save(self.out/'init.json',h.hexdigest())
        self.order.update(('\n'.join(data_batch['sample_id'])+'\n').encode())
    def after_train_epoch(self,runner):
        with (self.out/'orders.txt').open('a') as fh:print(self.order.hexdigest(),file=fh)
        self.order=hashlib.sha256()
        save(self.out/'progress.json',dict(epoch=runner.epoch+1,step=runner.iter))
def train(name,arm,seed,samples,labels=None,*,horizontal_mirror=False):
    release=HERE/'evidence'/name
    if (release/'complete.json').exists():
        done=read(release/'complete.json')
        assert done['membership']==samples and done['freeze_sha256']==sha(HERE/'freeze.json')
        return
    folder=WORK/name
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/f'attempt-{len(list(folder.glob("attempt-*")))+1:02d}'
    out.mkdir()
    side='camera' if arm=='camera' else 'sonar'
    cfg=template(arm)
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    cfg.train_dataloader.dataset.ann_file=stage(out/'data',side,'train',samples,labels)
    if arm=='c':
        cfg.train_dataloader.dataset.camera_dataset.ann_file=stage(out/'data','camera','train',samples)
    if arm=='camera':
        init=ROOT/'runs/recording-repartition-5890/assets/yolox_m_coco_backbone_neck.pth'
        for m in (cfg.model.camera_backbone,cfg.model.camera_neck):m.init_cfg.checkpoint=str(init)
    steps=math.ceil(len(samples)/8)
    cfg.custom_hooks=[h for h in cfg.custom_hooks if h.type not in ('RankKDSonarValHook','WeakCoverageSonarValHook','WeakCoverageTeacherValHook','SceneStratifiedLearningRateHook')]
    cfg.custom_hooks.append(dict(type='SceneStratifiedLearningRateHook',total_updates=steps*50))
    from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook
    cfg.randomness=dict(seed=seed,deterministic=True)
    cfg.env_cfg.cudnn_benchmark=False
    cfg.train_dataloader.update(num_workers=0,persistent_workers=False)
    cfg.work_dir=str(out);cfg.default_hooks.checkpoint.update(interval=50,max_keep_ckpts=1)
    if horizontal_mirror:
        assert arm == 'core'
        cfg.known_deviations.augmentation = 'SonarMirror, deterministic by seed, epoch and sample ID'
    cfg.default_hooks.logger.interval=steps
    assert cfg.train_cfg.max_epochs==50 and cfg.train_dataloader.batch_size==8
    if arm=='c':
        camera=read(HERE/'evidence/camera/complete.json')
        cfg.rank_kd.teacher_checkpoint=camera['weights'];cfg.rank_kd.teacher_config=camera['config']
    cfg.dump(str(out/'config.py'))
    with trusted_torch_load():
        runner=Runner.from_cfg(cfg);runner.register_hook(Audit(out))
        if horizontal_mirror:
            from sonar_2655_combinations_runtime import SonarMirror
            runner.register_hook(SonarMirror(seed))
        if arm=='c':
            camera=read(HERE/'evidence/camera/complete.json')
            assert sha(Path(camera['weights']))==camera['weight_sha256']
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                teacher=MODELS.build(Config.fromfile(camera['config'],import_custom_modules=False).model)
                teacher.load_state_dict(torch.load(camera['weights'],map_location='cpu',weights_only=True)['state_dict'])
                teacher.cuda().eval().requires_grad_(False)
            runner.register_hook(RankKDHook(teacher,random.Random(0).sample(range(len(samples)),min(12,len(samples))),response_fn=cmold_responses,minimum_objectness=.10))
        runner.train()
        assert runner.iter==steps*50
        saved=torch.load(out/'epoch_50.pth',map_location='cpu',weights_only=False)
        state=identified_state(saved,'raw')
        assert equal_state(state,runner.model.state_dict())
        raw=out/'raw.pth';torch.save(dict(state_dict=state),raw)
        destination=F['val'] if arm!='core' else sorted(set(F['train'])-set(F['core']))
        spec=deepcopy(template('camera' if arm=='camera' else 'a').train_dataloader)
        spec.dataset.ann_file=stage(out/'infer',side,'inference',destination,hidden=True)
        spec.update(num_workers=0,persistent_workers=False,drop_last=False)
        spec.sampler=dict(type='DefaultSampler',shuffle=False)
        install_nms_cpu_fallback()
        det=predict(runner.model,spec,destination,side)
    save(release/'predictions.json',det)
    save(release/'complete.json',dict(name=name,membership=samples,freeze_sha256=sha(HERE/'freeze.json'),
         weights=str(raw),config=str(out/'config.py'),weight_sha256=sha(raw),orders_sha256=sha(out/'orders.txt'),initial=read(out/'init.json'),
         eval_members=destination,predictions_sha256=sha(release/'predictions.json'),seed=seed,steps=steps*50,teacher_sha256=camera['weight_sha256'] if arm=='c' else None))
def main():
    arg=sys.argv[1]
    if arg=='camera':train('camera','camera',0,F['train'])
    elif arg=='core':train('core','core',0,F['core'])
    elif arg in ('corrected-c-0', 'corrected-c-1'):
        original = read(HERE / 'pseudo-final.json')
        path = HERE / 'pseudo-final-class-corrected-8.json'
        assert sha(path) == 'a7b05f82eec72255875160cfbd7cdf78fe75687776fdcd3998238affb8831de6'
        corrected = read(path)
        members = corrected['members']
        labels = corrected['labels']
        assert members == original['members'] and len(set(members)) == len(members) == 382
        changes = []
        for sample in members:
            box, category = original['labels'][sample]
            assert labels[sample] == [box, F['rows'][sample]['cat']]
            if category != labels[sample][1]:
                changes.append((category, labels[sample][1]))
        assert changes == [(3, 2)] * 8
        train(arg, 'c', int(arg[-1]), members, labels)
    else:
        release=read(HERE/'pseudo-final.json');mode,arm,seed=arg.split('-')
        assert mode in ('existing','mixed') and arm in ('a','c') and seed in ('0','1')
        train(arg,arm,int(seed),release['members'],release['labels'] if mode=='mixed' else None)
        if all((HERE/'evidence'/f'{kind}-{arm_}-{s}'/'complete.json').is_file()
               for kind in ('existing','mixed') for arm_ in ('a','c') for s in (0,1)):
            from settle import main as settle
            settle()
if __name__=='__main__':main()

