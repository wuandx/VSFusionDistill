"""Read back the resolved config for a completed arm and compare with Table 2."""
import sys
from common import *

def check(name):
    meta=read(ROOT/name/'complete.json')
    path=Path(meta['config'])
    assert sha(path)==meta['config_sha256']
    cfg=Config.fromfile(str(path),import_custom_modules=False)
    arm=meta['arm']
    camera=arm=='camera'
    stage=arm in ('finetune','camera')
    epochs=50 if arm=='finetune' else 200
    assert meta['epochs']==cfg.train_cfg.max_epochs==cfg.max_epochs==epochs
    assert cfg.train_dataloader.batch_size==8 and not cfg.train_dataloader.drop_last
    optim=cfg.optim_wrapper.optimizer
    assert (optim.type,optim.lr,optim.momentum,optim.weight_decay)==('SGD',.00125,.9,.0005)
    sched=[h for h in cfg.custom_hooks if h.type=='SceneStratifiedLearningRateHook']
    assert len(sched)==1 and sched[0].total_updates==epochs*260 and cfg.param_scheduler==[]
    from scene_stratified_camera_runtime import SceneStratifiedLearningRateHook
    schedule=SceneStratifiedLearningRateHook(epochs*260)
    assert abs(schedule.value(0)-optim.lr)<1e-15 and schedule.value(epochs*260-1)==.0000625
    side='camera' if camera else 'sonar'
    backbone=cfg.model[side+'_backbone']
    assert (backbone.deepen_factor,backbone.widen_factor)==(.33,.5)
    assert cfg.model[side+'_neck'].out_channels==128
    assert cfg.model['camera_head' if camera else 'uncoupled_sonar_head'].num_classes==3
    test=cfg.model.test_cfg
    assert (test.score_thr,test.nms.iou_threshold,test.max_per_img)==(.01,.65,100)
    assert cfg.randomness.seed==meta['seed'] and cfg.randomness.deterministic
    if cfg.resume:
        resume=read(path.parent/'recovery.json')
        assert cfg.load_from==resume['checkpoint'] and sha(Path(cfg.load_from))==resume['sha256']
    assert tuple(cfg.img_scale)==(640,640)
    if not stage:
        assert cfg.known_deviations.initialization==read(ROOT/'finetune/complete.json')['weights']
        if not cfg.resume:
            assert cfg.load_from==cfg.known_deviations.initialization
        assert (arm=='c')==(cfg.train_dataloader.dataset.type=='RankKDTrainDataset')
    if arm=='c':
        kd=cfg.rank_kd
        assert (kd.temperature,kd.objectness_weight,kd.classification_weight,kd.minimum_objectness,kd.overall_weight)==(2,.5,.5,.10,1)
        assert sha(Path(kd.teacher_checkpoint))==meta['teacher_sha256']
    save(path.parent/'config-check.json',dict(arm=arm,seed=meta['seed'],epochs=epochs,steps=meta['updates'],
         batch=8,optimizer=optim.type,start_lr=schedule.value(0),end_lr=schedule.value(epochs*260-1),
         momentum=optim.momentum,weight_decay=optim.weight_decay,weight_decay_exemptions=dict(cfg.optim_wrapper.paramwise_cfg),
         nesterov=optim.nesterov,clip_grad=dict(cfg.optim_wrapper.clip_grad),score=test.score_thr,nms=test.nms.iou_threshold,
         max_dets=test.max_per_img,config_sha256=sha(path),backbone_checkpoint_sha256=sha(Path(backbone.init_cfg.checkpoint)) if camera else None))

if __name__=='__main__':
    check(sys.argv[1])
