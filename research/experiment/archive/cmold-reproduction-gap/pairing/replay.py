"""Swap camera response banks across fixed allowed samples, keeping the whole bank unchanged."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
import torch
from mmdet.registry import DATASETS,MODELS
from mmdet.utils import register_all_modules
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.utils import import_modules_from_strings
from rank_kd_runtime import cmold_responses,select_confident

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
WORK=Path.home()/'workspace/data/cmold-gap-raw-fan-384'
RUN=ROOT/'runs/cmold-topk-4787'

def read(path): return json.loads(path.read_bytes())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def donors(rows):
    groups=defaultdict(list)
    for row in rows: groups[row['labels_sonar'][0]].append((row['recording'],row['sample_id']))
    groups={cat:sorted(data) for cat,data in groups.items()}
    assert set(groups)=={0,1,2} and all(len(v)==128 for v in groups.values())
    same,other={},{}
    for cat,items in groups.items():
        step=max(Counter(rec for rec,name in items).values())
        for i,(rec,name) in enumerate(items):
            donor=items[(i+step)%128]
            assert rec!=donor[0]
            same[name]=donor[1]
            other[name]=groups[(cat+1)%3][i][1]
    assert set(same)==set(same.values())==set(other.values())
    return same,other

def model(cfg, ckpt):
    m=MODELS.build(cfg.model)
    m.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    return m.eval().cuda().requires_grad_(False)

@torch.no_grad()
def candidates(m,data,side):
    packed=m.data_preprocessor(data,training=False)
    h=m.camera_head if side=='camera' else m.uncoupled_sonar_head
    outputs=h(getattr(m,'extract_'+side+'_feat')(packed['inputs'][side]))
    obj,cls,n=select_confident(h,outputs,packed['data_samples'][side],minimum_objectness=.10)
    return {s:(obj[i:i+1,:int(n[i])].cpu(), cls[i:i+1,:int(n[i])].cpu(),n[i:i+1].cpu())
            for i,s in enumerate(data['sample_id'])}

def actual_gradient(student,target):
    a,b,n=student
    a=a.detach().requires_grad_();b=b.detach().requires_grad_()
    losses=cmold_responses((a,b,n),target)
    # The deployed loss applies 1/K per image. These shapes match the same student ranks across interventions.
    g1,g2=torch.autograd.grad(losses['kd/loss_obj']+losses['kd/loss_cls'],(a,b))
    return (g1,g2),[float(losses[k].detach()) for k in ('kd/loss_obj','kd/loss_cls','kd/mean_pairs')]

def main():
    torch.set_num_threads(2)
    register_all_modules()
    cfg=Config.fromfile(str(RUN/'b-cmold/train/resolved_config.py'),import_custom_modules=False)
    import_modules_from_strings(**cfg.custom_imports)
    spec=cfg.train_dataloader.dataset
    spec.ann_file=str(WORK/'raw/sonar-train-dataset.json')
    spec.camera_dataset.ann_file=str(WORK/'camera/camera-train-dataset.json')
    ds=DATASETS.build(spec)
    assert len(ds)==384
    sources=read(WORK/'freeze.json')
    assert sources['roles']['train']==[r['sample_id'] for r in ds.data_list]
    for r in ds.data_list:
        sid=r['sample_id'];camera=ds.camera.data_list[ds.camera_indices[sid]]
        for side,path in [('raw',Path(r['fp_sonar'])),('camera',Path(camera['fp_camera']))]:
            assert sha(path)==sources['sha256'][path.relative_to(WORK).as_posix()]
    same,other=donors(ds.data_list)
    actual=read(HERE.parent/'hard-loss/results.json')['weights']
    ckpts={'teacher':Path(cfg.rank_kd.teacher_checkpoint),'A':RUN/'a-sonar/train/raw_epoch_50.pth','CMOLD':RUN/'b-cmold/train/raw_epoch_50.pth'}
    assert {k:sha(p) for k,p in ckpts.items()}==actual
    models={'teacher':model(Config.fromfile(cfg.rank_kd.teacher_config,import_custom_modules=False),ckpts['teacher']),
            'A':model(cfg,ckpts['A']), 'CMOLD':model(cfg,ckpts['CMOLD'])}
    bank={k:{} for k in ckpts}
    for offset in range(0,384,8):
        batch=pseudo_collate([ds[i] for i in range(offset,offset+8)])
        camera=batch.pop('teacher_batch')
        for k,m in models.items():
            optical=k=='teacher'
            bank[k].update(candidates(m,camera if optical else batch,'camera' if optical else 'sonar'))
    totals={}
    for who in ('A','CMOLD'):
        by_mode={mode:[] for mode in ('same','other')}
        for sid in sources['roles']['train']:
            student=bank[who][sid]; target=bank['teacher'][sid]
            true_g,true_values=actual_gradient(student,target)
            for mode,donor in [('same',same[sid]),('other',other[sid])]:
                t=bank['teacher'][donor]
                altered,vals=actual_gradient(student,t)
                common=min(int(target[2]),int(t[2]))
                assert common>0
                op=(target[0][0,:common].sigmoid()-t[0][0,:common].sigmoid()).abs().mean()
                cp=((target[1][0,:common]/2).softmax(-1)-(t[1][0,:common]/2).softmax(-1)).abs().mean()
                by_mode[mode].append(dict(id=sid,donor=donor,obj_prob_mae=float(op),cls_prob_mae=float(cp),
                       gradient_obj_l1=float((true_g[0]-altered[0]).abs().sum()),gradient_cls_l1=float((true_g[1]-altered[1]).abs().sum()),
                       true_kd=true_values,altered_kd=vals))
        totals[who]={mode:{'images':len(rows),'means':{k:mean(r[k] for r in rows) for k in
                       ('obj_prob_mae','cls_prob_mae','gradient_obj_l1','gradient_cls_l1')},
                       'changed_K':sum(r['true_kd'][2]!=r['altered_kd'][2] for r in rows),'rows':rows}
                     for mode,rows in by_mode.items()}
    result=dict(weights=actual,freeze_sha256=sha(WORK/'freeze.json'),script_sha256=sha(Path(__file__)),protocol_sha256=sha(HERE/'protocol.md'),students=totals)
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:{v:vals['means'] for v,vals in modes.items()} for k,modes in totals.items()})

if __name__=='__main__':main()
