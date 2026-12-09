"""On the same frozen head output, vary only the candidate selection threshold."""
import hashlib
import itertools
import json
from pathlib import Path
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.utils import import_modules_from_strings
from mmdet.registry import DATASETS,MODELS
from mmdet.utils import register_all_modules
from train import HERE,SOURCE,read,save,sha
from rank_kd_runtime import select_confident
from scene_baseline_runtime import identified_state
from sonar_2655_combinations_runtime import SonarMirror

THRESHOLDS=(.01,.03,.10,.30)

def outputs(model, batch, mode):
    packed=model.data_preprocessor(batch,training=False)
    head=model.camera_head if mode=='camera' else model.uncoupled_sonar_head
    feature=getattr(model,'extract_'+mode+'_feat')(packed['inputs'][mode])
    preds=head(feature)
    return [select_confident(head,preds,packed['data_samples'][mode],minimum_objectness=t) for t in THRESHOLDS]

@torch.no_grad()
def main():
    torch.set_num_threads(4)
    register_all_modules()
    teacher_root=SOURCE/'camera-teacher/train'
    tcfg=Config.fromfile(str(teacher_root/'resolved_config.py'),import_custom_modules=False)
    import_modules_from_strings(**tcfg.custom_imports)
    teacher=MODELS.build(tcfg.model).eval()
    teacher_path=teacher_root/'raw_epoch_50.pth'
    assert sha(teacher_path)==read(teacher_root/'status.json')['raw_sha256']
    teacher.load_state_dict(torch.load(teacher_path,map_location='cpu',weights_only=True)['state_dict'])
    all_results={}
    for seed,objective in itertools.product((0,1),('native','eq21','eq21_23')):
        group=HERE/f'prefix-{objective}-c-{seed}'
        cfg=Config.fromfile(str(group/'resolved_config.py'),import_custom_modules=False)
        import_modules_from_strings(**cfg.custom_imports)
        data=DATASETS.build(cfg.train_dataloader.dataset)
        idx=sorted(range(len(data)),key=lambda j:hashlib.sha256(data.data_list[j]['sample_id'].encode()).digest())[:96]
        names=[data.data_list[j]['sample_id'] for j in idx]
        if all_results: assert names==selected
        selected=names
        model=MODELS.build(cfg.model).eval()
        ck=group/'epoch_2.pth'
        assert sha(ck)==read(group/'complete.json')['final_checkpoint_sha256']
        model.load_state_dict(identified_state(torch.load(ck,map_location='cpu',weights_only=False),'raw'))
        mirror=SonarMirror(seed)
        totals={t:dict(active=0,teacher_present=0,student_present=0,pairs=0,teacher_top1_correct=0,
                       student_top1_correct=0) for t in THRESHOLDS}
        for j in range(0,len(idx),8):
            batch=pseudo_collate([data[i] for i in idx[j:j+8]])
            mirror.apply(batch,1)
            cameras=batch.pop('teacher_batch')
            labels=torch.cat([s.gt_instances.labels for s in batch['data_samples_sonar']])
            assert batch['sample_id']==cameras['sample_id']
            for t, student, target in zip(THRESHOLDS,outputs(model,batch,'sonar'),outputs(teacher,cameras,'camera'),strict=True):
                _,sc,sn=student
                _,tc,tn=target
                k=sn.minimum(tn)
                out=totals[t]
                for name,value in [('active',k>0),('teacher_present',tn>0),('student_present',sn>0),
                                   ('pairs',k),('teacher_top1_correct',(tc[:,0].argmax(-1)==labels)&(tn>0)),
                                   ('student_top1_correct',(sc[:,0].argmax(-1)==labels)&(sn>0))]:
                    out[name]+=int(value.sum())
        all_results[group.name]=totals
    save(HERE/'threshold-results.json',dict(seed_members=selected,mode='CPU eval, epoch 2 real weights, epoch 2 training mirror schedule',
         teacher_sha256=sha(teacher_path),script_sha256=sha(Path(__file__)),results=all_results))

if __name__=='__main__':
    main()
