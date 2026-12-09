"""Validate all published COCO labels through the existing native-sonar loader."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

from select_review import HERE, ROOT, SPLIT, fingerprint, load, write

STUDENT = ROOT/'experiment/archive/sonar-human-pseudo-kd/core210'
sys.path.insert(0,str(STUDENT))
import run
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    file=HERE/'train2091-core420.coco.json'
    coco=load(file)
    assert fingerprint(file)==load(HERE/'verification.json')['output_sha256']
    split=load(SPLIT)
    refs={r['image']['sample']:r for r in split['modalities']['sonar']['train']}
    targets={a['image_id']:(a['bbox'],a['category_id']) for a in coco['annotations']}
    labels={r['sample']:targets[r['id']] for r in coco['images']}
    samples=[r['sample'] for r in coco['images']]
    assert len(set(samples))==len(targets)==len(samples)==420
    staged=run.stage(args.cache.resolve(),'train',samples,refs,labels)
    recipe=STUDENT/'evidence/core210/config.py'
    cfg=run.Config.fromfile(str(recipe),import_custom_modules=False)
    run.register_all_modules()
    run.import_modules_from_strings(**cfg.custom_imports)
    cfg.train_dataloader.dataset.ann_file=str(staged)
    loader=run.Runner.build_dataloader(cfg.train_dataloader,seed=0)
    visited=[]
    batches=0
    for batch in loader:
        batches+=1
        for s, ds in zip(batch['sample_id'],batch['data_samples_sonar'],strict=True):
            visited.append(s)
            (x,y,w,h),cat=labels[s]
            sx,sy=ds.metainfo['scale_factor']
            expected=[x*sx,y*sy,(x+w)*sx,(y+h)*sy]
            assert ds.gt_instances.labels.tolist()==[cat-1], s
            assert max(abs(a-b) for a,b in zip(expected,ds.gt_instances.bboxes[0].tolist(),strict=True))<.001,s
    assert len(visited)==len(set(visited))==420 and set(visited)==set(samples) and batches==53
    proof=dict(images=len(visited),batch_size=8,batches=batches,coco_sha256=fingerprint(file),
               loader_sha256=fingerprint(staged),order_sha256=sha256(('\n'.join(visited)+'\n').encode()).hexdigest(),
               template_sha256=fingerprint(recipe))
    write(HERE/'loader-check.json',proof)
    print(proof,flush=True)


if __name__=='__main__':
    main()
