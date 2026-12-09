"""Verify both local packed modalities, including every historical class conflict."""
import sys
from pathlib import Path
import torch
from mmengine.runner import Runner
from stage_local import WORK,EV,copy
sys.path.insert(0,str(WORK))
from common import ROOT,read,save,sha,train_spec

def main():
    prior={r['sample']:r for r in read(ROOT/'loader-audit.json')}
    loader=Runner.build_dataloader(train_spec('c'),seed=0)
    seen=set()
    conflicts=[]
    for batch in loader:
        for n,s in enumerate(batch['sample_id']):
            assert s not in seen and batch['teacher_batch']['sample_id'][n]==s
            seen.add(s)
            for side,view in [('sonar',batch),('camera',batch['teacher_batch'])]:
                ds=view[f'data_samples_{side}'][n]
                row=prior[s][side]
                assert ds.sample_id==s and ds.coco_image_id==row['id']
                assert ds.gt_instances.labels.tolist()==[row['loaded_label']]
                assert torch.equal(ds.gt_instances.bboxes,torch.tensor([row['loaded_xyxy']]))
            if prior[s]['conflict']:
                conflicts.append(s)
    assert set(prior)==seen and len(seen)==2077 and len(conflicts)==85 and len(loader)==260
    result=ROOT/'local-paired-loader.json'
    save(result,dict(count=len(seen),steps=len(loader),conflict_ids=sorted(conflicts),audit_sha256=sha(ROOT/'loader-audit.json')))
    copy(result,EV/result.name)
    print('Local paired loader matches all 2077 frozen pairs, including all 85 conflicts.')
if __name__=='__main__':
    main()
