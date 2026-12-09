"""Frozen matched raw/polar2 A/C experiment on Train384 and Val445."""
import argparse
import csv
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import shutil

from compare import (DATA, FOLDERS, Geometry, MetadataShim, OUT, ROOT, RUN, SOURCE, cv2,
                     load_beam_tables, lookup, np, official_reference, sha)
import torch
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from aodet.torch_load_compat import trusted_torch_load
from rank_kd_runtime import RankKDHook, cmold_responses
from scene_baseline_runtime import equal_state, identified_state

WORK = Path.home()/'workspace/data/cmold-gap-raw-fan-384'
REGISTRY = ROOT/'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/recordings.json'
PROTOCOL = OUT/'training-protocol.md'


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def subset(rows):
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        groups[row['labels_sonar'][0]][row['recording']].append(row)
    result=[]
    for recordings in groups.values():
        pools=[sorted(recordings[rec],key=lambda r:hashlib.sha256(r['sample_id'].encode()).digest())
               for rec in sorted(recordings)]
        each=sorted(((i,j,row) for j,pool in enumerate(pools) for i,row in enumerate(pool)), key=lambda x:x[:2])
        result.extend(row for i,j,row in each[:128])
    assert len(result)==384
    return sorted(result,key=lambda r:r['sample_id'])


class Renderer:
    def __init__(self):
        self.metadata={}
        self.cache={}
        self.tables=load_beam_tables()
        self.official=official_reference(self.tables)

    def pair(self, row, img):
        rec=row['recording']
        folder=SOURCE/FOLDERS[row['labels_sonar'][0]]/rec
        if not folder.is_dir() and row['labels_sonar']==[0]:
            folder=SOURCE/'100lbs_bomb_(floor)'/rec
        if rec not in self.metadata:
            with (folder/'aris_frame_meta.csv').open() as stream:
                self.metadata[rec]={int(m['FrameIndex']):m for m in csv.DictReader(stream)}
        frame=int(row['sample_id'].rsplit('_',1)[-1])
        original=folder/'aris_raw'/f'{frame:04d}.pgm'
        assert np.array_equal(img,cv2.imread(str(original),cv2.IMREAD_GRAYSCALE)), original
        m=self.metadata[rec][frame]
        params={k:float(m[k]) for k in ('SoundSpeed','SampleStartDelay','SamplePeriod')}
        params.update({k:int(m[k]) for k in ('PingMode','SamplesPerBeam')})
        key=tuple(params.values())
        first=key not in self.cache
        if first:
            self.cache[key]=lookup(Geometry(params,self.tables[img.shape[1]],1000))
        lut=self.cache[key]
        fan=np.r_[0,img.ravel()].astype(np.uint8)[lut]
        x,y,w,h=row['boxes_sonar'][0]
        yy,xx=np.ogrid[:img.shape[0],:img.shape[1]]
        mask=(xx+.5>=x)&(xx+.5<x+w)&(yy+.5>=y)&(yy+.5<y+h)
        mapped=np.r_[False,mask.ravel()][lut]
        fy,fx=np.where(mapped)
        assert len(fy)>0
        if first:
            assert np.array_equal(self.official(img,0,MetadataShim(params),1000),fan)
            assert np.array_equal(self.official(mask.astype(np.uint8),0,MetadataShim(params),1000),mapped)
        return fan,[int(fx.min()),int(fy.min()),int(fx.ptp()+1),int(fy.ptp()+1)]


def stage():
    WORK.mkdir(parents=True,exist_ok=True)
    assert not (WORK/'freeze.json').exists()
    registry=read(REGISTRY)
    camera=DATA.parent/'camera'
    camrows={r['sample_id']:r for r in read(camera/'camera-train-dataset.json')}
    source_ledger=read(DATA/'files-sha256.json')
    camera_ledger=read(camera/'files-sha256.json')
    inputs=read(RUN/'b-cmold/train/inputs.json')
    assert sha(DATA/'files-sha256.json')==inputs['sonar_camera_data']['sonar']
    assert sha(camera/'files-sha256.json')==inputs['sonar_camera_data']['camera']
    render=Renderer()
    freeze=dict(roles={},sha256={},protocol_sha256=sha(PROTOCOL),source_inputs=inputs['sonar_camera_data'])
    for mode in ('raw','fan','camera'):
        (WORK/mode/'images').mkdir(parents=True,exist_ok=True)
    train_recs=set()
    for role,count in [('train',384),('val',445)]:
        rows=read(DATA/f'sonar-{role}-dataset.json')
        rows=[r for r in rows if not registry[r['recording']]['original_research_held_out']]
        rows=subset(rows) if role=='train' else rows
        assert len(rows)==count
        recs={r['recording'] for r in rows}
        if role=='train':
            train_recs=recs
        else:
            assert recs.isdisjoint(train_recs)
        ids={r['coco_sonar_image_id'] for r in rows}
        assert len(ids)==count
        gt=read(DATA/f'sonar-{role}-coco.json')
        gt['images']=[im for im in gt['images'] if im['id'] in ids]
        gt['annotations']=[a for a in gt['annotations'] if a['image_id'] in ids]
        assert len(gt['images'])==len(gt['annotations'])==count
        cams=[]
        outrows={'raw':[],'fan':[]}
        gts={k:deepcopy(gt) for k in outrows}
        fim={im['id']:im for im in gts['fan']['images']}
        fgt={a['image_id']:a for a in gts['fan']['annotations']}
        for r in rows:
            name=r['sample_id']
            filename=f'images/{name}.png'
            source=DATA/r['fp_sonar']
            assert sha(source)==source_ledger[r['fp_sonar']]==r['source_image_sha256']
            raw=cv2.imread(str(source),cv2.IMREAD_GRAYSCALE)
            fan,box=render.pair(r,raw)
            for mode,array,target in [('raw',raw,r['boxes_sonar'][0]),('fan',fan,box)]:
                dest=WORK/mode/filename
                if dest.exists():
                    assert np.array_equal(cv2.imread(str(dest),cv2.IMREAD_GRAYSCALE),array)
                elif mode=='raw': shutil.copyfile(source,dest)
                else: assert cv2.imwrite(str(dest),array)
                outrows[mode].append(dict(r,fp_sonar=filename,width=array.shape[1],height=array.shape[0],
                                         boxes_sonar=[target],source_image_sha256=sha(dest)))
                freeze['sha256'][f'{mode}/{filename}']=sha(dest)
            iid=r['coco_sonar_image_id']
            fim[iid].update(width=fan.shape[1],height=fan.shape[0])
            fgt[iid].update(bbox=box,area=box[2]*box[3])
            if role=='train':
                cr=camrows[name]
                assert cr['labels_camera']==r['labels_sonar'] and cr['recording']==r['recording']
                src=camera/cr['fp_camera']
                assert sha(src)==camera_ledger[cr['fp_camera']]
                rel='images/'+src.name
                dest=WORK/'camera'/rel
                if dest.exists(): assert sha(dest)==sha(src)
                else: shutil.copyfile(src,dest)
                cams.append(dict(cr,fp_camera=rel))
                freeze['sha256']['camera/'+rel]=sha(dest)
        for mode,records in outrows.items():
            by_id={r['coco_sonar_image_id']:r for r in records}
            for image in gts[mode]['images']:
                image['file_name']=by_id[image['id']]['fp_sonar']
            for file, contents in [(f'sonar-{role}-dataset.json',records),(f'sonar-{role}-coco.json',gts[mode])]:
                path=WORK/mode/file
                save(path,contents)
                freeze['sha256'][f'{mode}/{file}']=sha(path)
        if cams:
            path=WORK/'camera/camera-train-dataset.json'
            save(path,cams)
            freeze['sha256']['camera/camera-train-dataset.json']=sha(path)
        freeze['roles'][role]=[r['sample_id'] for r in rows]
    freeze['official_renders_verified']=len(render.cache)
    save(WORK/'freeze.json',freeze)
    print('staged',len(render.cache),flush=True)


class Audit(Hook):
    def __init__(self,out):
        self.out=out
        self.ids=hashlib.sha256()

    def before_train_iter(self,runner,batch_idx,data_batch=None):
        if runner.iter==0:
            digest=hashlib.sha256()
            for name,tensor in runner.model.state_dict().items():
                digest.update(name.encode())
                digest.update(tensor.detach().cpu().numpy().tobytes())
            save(self.out/'initial.json',{'sha256':digest.hexdigest()})
        self.ids.update(('\n'.join(data_batch['sample_id'])+'\n').encode())

    def after_train_epoch(self,runner):
        with (self.out/'orders.txt').open('a') as stream:
            print(self.ids.hexdigest(),file=stream)
        self.ids=hashlib.sha256()


def train(mode,arm,seed):
    freeze=read(WORK/'freeze.json')
    assert freeze['protocol_sha256']==sha(PROTOCOL)
    for name,checksum in freeze['sha256'].items():
        assert sha(WORK/name)==checksum
    torch.set_num_threads(4)
    assert '5060 Ti' in torch.cuda.get_device_name()
    root=WORK/mode
    out=WORK/f'{mode}-{arm}-{seed}'
    out.mkdir()
    source=RUN/('a-sonar' if arm=='a' else 'b-cmold')/'train'
    cfg=Config.fromfile(str(source/'resolved_config.py'),import_custom_modules=False)
    register_all_modules()
    import_modules_from_strings(**cfg.custom_imports)
    cfg.randomness.seed=seed
    cfg.train_dataloader.update(num_workers=0,persistent_workers=False)
    cfg.train_dataloader.dataset.ann_file=str(root/'sonar-train-dataset.json')
    if arm=='c':
        cfg.train_dataloader.dataset.camera_dataset.ann_file=str(WORK/'camera/camera-train-dataset.json')
    cfg.work_dir=str(out)
    cfg.default_hooks.checkpoint.update(interval=50,max_keep_ckpts=1)
    cfg.default_hooks.logger.interval=48
    assert cfg.train_cfg.max_epochs==50 and cfg.train_dataloader.batch_size==8
    for hook in cfg.custom_hooks:
        if hook.type=='SceneStratifiedLearningRateHook': hook.total_updates=2400
        if hook.type in ('WeakCoverageSonarValHook','RankKDSonarValHook'):
            hook.update(interval=50,data_root=str(root),expected_count=445)
            if 'val_spec' in hook:
                hook.val_spec.dataset.ann_file=str(root/'sonar-val-dataset.json')
                hook.val_spec.update(num_workers=0,persistent_workers=False)
    cfg.dump(str(out/'resolved_config.py'))
    identity=read(RUN/'b-cmold/train/inputs.json')
    assert sha(Path(cfg.model.sonar_backbone.init_cfg.checkpoint))==identity['initialization_sha256']
    with trusted_torch_load():
        runner=Runner.from_cfg(cfg)
        assert len(runner.train_dataloader)==48
        runner.register_hook(Audit(out))
        if arm=='c':
            ckpt=Path(cfg.rank_kd.teacher_checkpoint)
            assert sha(ckpt)==identity['teacher_sha256']
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                teacher=MODELS.build(Config.fromfile(cfg.rank_kd.teacher_config,import_custom_modules=False).model)
                teacher.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['state_dict'],strict=True)
                teacher.cuda().eval().requires_grad_(False)
            runner.register_hook(RankKDHook(teacher,random.Random(0).sample(range(384),16),
                                            response_fn=cmold_responses,minimum_objectness=.10))
        runner.train()
        final=out/'epoch_50.pth'
        state=torch.load(final,map_location='cpu',weights_only=False)
        assert state['meta']['iter']==runner.iter==2400 and equal_state(identified_state(state,'raw'),runner.model.state_dict())
        metrics=out/'monitor_val_actual_raw_epoch050'
        m=read(metrics/'metrics.json')
        assert m['counts']['gt']==m['counts']['images']==445
        save(out/'complete.json',dict(arm=arm,mode=mode,seed=seed,updates=runner.iter,pooled=m['pooled'],
             init_sha256=identity['initialization_sha256'],teacher_sha256=identity['teacher_sha256'] if arm=='c' else None,
             protocol_sha256=sha(PROTOCOL),worker_sha256=sha(__file__),freeze_sha256=sha(WORK/'freeze.json'),
             final_sha256=sha(final),predictions_sha256=sha(metrics/'predictions.json'),order_sha256=sha(out/'orders.txt')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['stage','train'])
    p.add_argument('--mode',choices=['raw','fan'])
    p.add_argument('--arm',choices=['a','c'])
    p.add_argument('--seed',type=int,choices=[0,1])
    args=p.parse_args()
    if args.action=='stage': stage()
    else: train(args.mode,args.arm,args.seed)
