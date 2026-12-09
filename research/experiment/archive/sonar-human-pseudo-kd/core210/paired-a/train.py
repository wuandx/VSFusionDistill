"""Train and verify a matched pure-sonar A arm using one frozen pseudo-label file."""
import argparse
from collections import Counter
import math
from pathlib import Path
import shutil
import sys

from prepare import ARMS, EVIDENCE, HERE, read, sha, freeze

sys.path.insert(0,str(HERE.parent))
import run
from mmdet.registry import MODELS
import torch

EPOCHS = 50
UPDATES = 11650


class PairedOrder(run.VisitAudit):
    def __init__(self, out, targets, comparator):
        super().__init__(out, targets)
        self.order = []
        self.comparator = comparator

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        super().before_train_iter(runner, batch_idx, data_batch)
        if runner.iter == 0 and self.comparator:
            assert read(self.out/'initial.json') == read(self.comparator/'initial.json')
        self.order.extend(data_batch['sample_id'])

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1
        assert len(self.order) == len(self.labels) and set(self.order) == set(self.labels)
        assert self.checked == set(self.labels)
        mark = dict(epoch=epoch, samples=len(self.order), steps=runner.iter,
                    order_sha256=run.sha256(('\n'.join(self.order)+'\n').encode()).hexdigest())
        name=f'epoch-{epoch:02d}.json'
        freeze(self.out/'orders'/name,mark)
        if self.comparator:
            assert mark == read(self.comparator/'orders'/name), name
        self.order.clear()
        super().after_train_epoch(runner)


def check_inputs(evidence=EVIDENCE, protocol=HERE/'protocol.md', expected_images=1863):
    manifest = read(evidence/'inputs.json')
    assert manifest['protocol_sha256']==sha(protocol) and manifest['split_sha256']==sha(run.SPLIT)
    assert manifest['core210_sha256']==sha(run.CORE210)
    if 'core420_sha256' in manifest:
        assert manifest['core420_sha256']==sha(run.CORE420)
    assert len(manifest['members'])==len(set(manifest['members']))==manifest['images']==expected_images
    assert sha(run.GT)=='9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'
    return manifest


def stage(work,out,manifest,arm,evidence=EVIDENCE):
    split=read(run.SPLIT)
    refs={name:{r['image']['sample']:r for r in split['modalities']['sonar'][name]} for name in ('train','val')}
    label_path=evidence/f'{arm}-labels.coco.json'
    assert sha(label_path)==manifest['label_sha256s'][arm]
    labels=read(label_path)
    samples=[r['sample'] for r in labels['images']]
    assert samples==manifest['members'] and set(samples)<=refs['train'].keys()
    assert set(samples).isdisjoint(refs['val']) and set(samples).isdisjoint(split['membership']['holdout'])
    assert {r['recording'] for r in labels['images']}.isdisjoint(r['image']['recording'] for r in refs['val'].values())
    targets={a['image_id']:[a['bbox'],a['category_id']] for a in labels['annotations']}
    targets={im['sample']:targets[im['id']] for im in labels['images']}
    assert all(im['image_sha256']==refs['train'][im['sample']]['bytes'] for im in labels['images'])
    train=run.stage(out/'train-inputs','train',samples,refs['train'],targets)

    gt=read(run.GT)
    frozen_val={r['image']['id']:r for r in refs['val'].values()}
    assert len(frozen_val)==len(gt['images'])==len(gt['annotations'])==725
    for row in gt['images']:
        im=frozen_val[row['id']]['image']
        assert (row['sample'],row['width'],row['height'])==(im['sample'],im['width'],im['height'])
    for row in gt['annotations']:
        a=frozen_val[row['image_id']]['annotation']
        assert (row['bbox'],row['category_id'])==(a['bbox'],a['category_id'])
    val_ids=sorted(frozen_val)
    val=run.stage(work/'val-inputs','val',[frozen_val[i]['image']['sample'] for i in val_ids],refs['val'])
    return train,val,val_ids,targets


def config(work,train_path,checkpoint,images=1863,log_interval=None):
    cfg=run.Config.fromfile(str(run.OLD/'config.py'), import_custom_modules=False)
    cfg.train_dataloader.dataset.ann_file=str(train_path)
    for part in (cfg.model.sonar_backbone,cfg.model.sonar_neck):
        part.init_cfg.checkpoint=str(checkpoint)
    assert cfg.train_dataloader.batch_size==8
    assert cfg.model.uncoupled_sonar_head.type=='YOLOXHead'
    assert cfg.model.camera_backbone is None and cfg.model.camera_head is None and cfg.model.fusion.type=='NoneFusion'
    assert cfg.model.loss_weights==dict(camera=0.0,fused_sonar=0.0,uncoupled_sonar=1.0)
    assert cfg.randomness==dict(seed=0,deterministic=True) and cfg.known_deviations.augmentation is False
    steps=math.ceil(images/cfg.train_dataloader.batch_size)
    cfg.train_cfg=dict(type='EpochBasedTrainLoop',max_epochs=EPOCHS)
    for hook in cfg.custom_hooks:
        if hook.type=='SceneStratifiedLearningRateHook':
            hook.total_updates=steps*EPOCHS
    cfg.default_hooks.checkpoint.update(interval=5,max_keep_ckpts=2,save_last=True)
    cfg.default_hooks.logger.interval=steps if log_interval is None else log_interval
    cfg.work_dir=str(work)
    return cfg


def load_trained(out,loader_cfg,targets,comparator,updates):
    checkpoint=out/f'epoch_{EPOCHS}.pth'
    audit=PairedOrder(out,targets,comparator)
    live=None
    if not checkpoint.exists():
        runner=run.Runner.from_cfg(loader_cfg)
        runner.register_hook(audit)
        runner.train()
        assert runner.iter == updates
        live=runner.model
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['meta']['epoch']==EPOCHS and saved['meta']['iter']==updates
    raw=run.identified_state(saved,'raw')
    if live is not None:
        assert run.equal_state(raw,live.state_dict())
    torch.save(dict(state_dict=raw),out/'raw.pth')
    if live is None:
        live=MODELS.build(loader_cfg.model)
        live.load_state_dict(raw,strict=True)
        live.cuda()
    return live


def train(arm,work,coco,*,evidence=EVIDENCE,protocol=HERE/'protocol.md',arms=ARMS,images=1863,monitor=False):
    inputs=check_inputs(evidence,protocol,images)
    assert sha(coco)=='4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760'
    release=evidence/arm
    if (release/'complete.json').exists():
        assert read(release/'complete.json')['inputs_sha256']==sha(evidence/'inputs.json')
        return
    out=work/arm/'train' if monitor else work/arm
    (out/'orders').mkdir(parents=True,exist_ok=True)
    train_path,val,ids,targets=stage(work,out,inputs,arm,evidence)
    run.register_all_modules()
    cfg=config(out,train_path,coco,images=images,log_interval=40 if monitor else None)
    steps=math.ceil(images/cfg.train_dataloader.batch_size)
    updates=EPOCHS*steps
    run.import_modules_from_strings(**cfg.custom_imports)
    if (out/'recipe.py').exists():
        before=run.Config.fromfile(str(out/'recipe.py'),import_custom_modules=False)
        assert cfg.to_dict()==before.to_dict()
    else:
        cfg.dump(str(out/'recipe.py'))
    if monitor:
        (out/'resolved_config.py').write_bytes((out/'recipe.py').read_bytes())
    start=out/'start.json'
    freeze(start,dict(inputs_sha256=sha(evidence/'inputs.json'),train_sha256=sha(train_path),val_sha256=sha(val),
                       checkpoint_sha256=sha(coco),gpu=torch.cuda.get_device_name(),nms=run.NMS_BACKEND,
                       code_sha256=sha(Path(__file__)),arm=arm,updates=updates,epochs=EPOCHS))
    if (out/'last_checkpoint').exists() and not (out/f'epoch_{EPOCHS}.pth').exists():
        cfg.resume=True
    with run.trusted_torch_load():
        comparator=evidence/arms[0] if arm==arms[1] else None
        live=load_trained(out,cfg,targets,comparator,updates)
        run.predict(live,cfg,val,ids,out)

    orders=[read(out/'orders'/f'epoch-{epoch:02d}.json') for epoch in range(1,EPOCHS+1)]
    assert [(r['epoch'],r['steps'],r['samples']) for r in orders]==[(e,e*steps,images) for e in range(1,EPOCHS+1)]
    start_info=read(start)
    completed=dict(**start_info,initial_sha256=read(out/'initial.json'),raw_sha256=sha(out/'raw.pth'),
                   recipe_sha256=sha(out/'recipe.py'),predictions_sha256=sha(out/'predictions.json'),
                   category_counts=dict(Counter(v[1] for v in targets.values())))
    (release/'orders').mkdir(parents=True,exist_ok=True)
    for file in ('recipe.py','start.json','initial.json','progress.json','raw.pth','predictions.json','evaluated-ids.json'):
        shutil.copyfile(out/file,release/file)
    for file in (out/'orders').glob('epoch-*.json'):
        shutil.copyfile(file,release/'orders'/file.name)
    freeze(release/'complete.json',completed)
    print(f'{arm}: {updates} updates, raw weights and {len(ids)} Validation image IDs verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=ARMS)
    parser.add_argument('work',type=Path)
    parser.add_argument('coco',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    train(args.arm,args.work.resolve(),args.coco.resolve())
