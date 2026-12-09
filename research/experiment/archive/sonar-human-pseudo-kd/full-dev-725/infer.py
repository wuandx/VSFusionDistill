from copy import deepcopy
from members import EXP,OUT,digest,read
import local_worker as w
import torch
from mmengine.config import Config
from mmengine.utils import import_modules_from_strings
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from aodet.cuda_compat import install_nms_cpu_fallback

def main():
    mem=read(OUT/'members.json')
    old=read(OUT/'old-725.coco.json')
    initial=w.F['val'];extra=sorted(set(mem['hashes'])-set(initial))
    assert len(initial)==54 and len(extra)==671
    for i in old['images']:
        s=i['sample']
        if s in initial:
            assert mem['hashes'][s]==w.F['rows'][s]['sonar']['sha256']
        else:
            w.F['rows'][s]=dict(rec=i['recording'],scene=i['scene'],image_id=i['id'],sonar=dict(
                path=i['file_name'],sha256=mem['hashes'][s],size=[i['width'],i['height']]))
    register_all_modules()
    spec=w.template('a')
    import_modules_from_strings(**spec.custom_imports)
    install_nms_cpu_fallback()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    def loader(samples,group):
        cfg=deepcopy(spec.train_dataloader)
        cfg.dataset.ann_file=w.stage(w.WORK/'full-dev-725'/group,'sonar','inference',samples,hidden=True)
        cfg.update(num_workers=0,persistent_workers=False,drop_last=False,sampler=dict(type='DefaultSampler',shuffle=False))
        return cfg
    prior_spec=loader(initial,'prior'); extra_spec=loader(extra,'extra')
    for seed in (0,1):
        for cond in ('existing','mixed'):
            for arm in ('a','c'):
                name=f'{cond}-{arm}-{seed}';link=EXP/'evidence'/name
                done=read(link/'complete.json');path=w.Path(done['weights'])
                assert digest(path)==done['weight_sha256'] and digest(link/'predictions.json')==done['predictions_sha256']
                output=OUT/'predictions'/f'{name}.json';proof=OUT/'checks'/f'{name}.json'
                if proof.exists():
                    assert read(proof)['predictions']==digest(output)
                    continue
                cfg=Config.fromfile(done['config'],import_custom_modules=False)
                model=MODELS.build(cfg.model)
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'],strict=True)
                model.cuda().eval()
                replay=w.predict(model,prior_spec,initial,'sonar')
                ref=read(link/'predictions.json')
                assert len(ref)==len(replay),(name,len(ref),len(replay))
                assert all((a['image_id'],a['category_id'])==(b['image_id'],b['category_id']) for a,b in zip(ref,replay)), name
                bd=max(abs(x-y) for a,b in zip(ref,replay) for x,y in zip(a['bbox'],b['bbox']))
                sd=max(abs(a['score']-b['score']) for a,b in zip(ref,replay))
                print(name,'anchor max differences',bd,sd,flush=True)
                assert bd<.05 and sd<.0002,(name,bd,sd)
                novel=w.predict(model,extra_spec,extra,'sonar')
                w.save(output,ref+novel)
                w.save(proof,dict(weight=digest(path),anchor_predictions=done['predictions_sha256'],anchor_count=len(ref),
                    bbox_max_diff=bd,score_max_diff=sd,additional_count=len(novel),predictions=digest(output),members=digest(OUT/'members.json')))
                print(name,'completed',flush=True)
                del model

if __name__=='__main__':main()
