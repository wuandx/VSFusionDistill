"""Build train manifests and audit both outputs of the actual paired loader."""
from collections import Counter
import os
import torch
from mmengine.runner import Runner
from common import *

def main():
    assert sha(ROOT/'core.pth') == CORE_SHA and sha(ROOT/'merged.json') == MERGED_SHA
    assert sha(DATA['sonar']/'sonar-val-coco.json') == GT_SHA
    assert sha(SOURCE/'freeze.json') == 'a19150531a37cbaec8f005f31d59154e4db923a0344fff92c1eef51438b37be5'
    frozen = read(SOURCE/'freeze.json')
    merged = read(ROOT/'merged.json')
    anns = {a['image_id']: a for a in merged['annotations']}
    by_id = {i['sample']: (i, anns[i['id']]) for i in merged['images']}
    assert len(anns) == len(by_id) == len(merged['annotations']) == len(merged['images']) == 2077
    members = [s for s in frozen['membership']['train'] if s in by_id]
    val = set(frozen['membership']['val'])
    assert len(members) == len(set(members)) == 2077 and len(val) == 725 and val.isdisjoint(members)
    assert Counter(a['label_source'] for i,a in by_id.values()) == {'core86_agent_review':86,'core86_detector_pseudo':1991}
    conflicts = set(read(ROOT/'comparison.json')['original_conflicts'])
    assert len(conflicts) == 85
    ledger_path = ROOT/'quality-ledger.json'
    assert sha(ledger_path) == merged['ledger_sha256']
    ledger = read(ledger_path)['rows']
    folder = ROOT/'data'
    folder.mkdir(exist_ok=True)
    refs = {}
    for side, parent in DATA.items():
        src = {r['sample_id']:r for r in read(parent/f'{side}-train-dataset.json')}
        origin = {r['image']['sample']:r for r in frozen['modalities'][side]['train']}
        rows = []
        for s in members:
            row = src[s].copy()
            raw = origin[s]
            im, ann = raw['image'], raw['annotation']
            assert row['recording'] == im['recording'] and row[f'coco_{side}_image_id'] == im['id']
            original_box, original_cat = ann['bbox'], ann['category_id']
            assert row[f'boxes_{side}'] == [original_box] and row[f'labels_{side}'] == [original_cat-1]
            box, cat = original_box, original_cat
            if side == 'sonar':
                i, a = by_id[s]
                assert i['recording'] == im['recording'] and [i['width'],i['height']] == [im['width'],im['height']]
                box, cat = a['bbox'], a['category_id']
                if a['label_source'] == 'core86_detector_pseudo':
                    assert (ledger[s]['state'],ledger[s]['cat'],ledger[s]['bbox']) == ('accepted',cat,box)
                assert (cat != original_cat) == (s in conflicts)
            row[f'boxes_{side}'], row[f'labels_{side}'] = [box], [cat-1]
            file = row[f'fp_{side}']
            dest = folder/file
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.exists():
                os.link(parent/file, dest)
            assert sha(dest) == raw['bytes']
            rows.append(row)
            refs.setdefault(s,{})[side] = dict(id=im['id'],category=cat,original_category=original_cat,
                bbox=box,sha256=raw['bytes'],size=[im['width'],im['height']])
        save(folder/f'{side}-train.json', rows)
    rec = {by_id[s][0]['recording'] for s in members}
    valrec = {r['image']['recording'] for r in frozen['modalities']['sonar']['val']}
    assert len(rec)==25 and len(valrec)==9 and rec.isdisjoint(valrec)
    loader = Runner.build_dataloader(train_spec('c'), seed=0)
    assert len(loader)==260
    audited = {}
    for batch in loader:
        for n,s in enumerate(batch['sample_id']):
            assert s not in audited and batch['teacher_batch']['sample_id'][n]==s
            record = dict(sample=s, conflict=s in conflicts, source=by_id[s][1]['label_source'])
            for side, sample_batch in [('sonar',batch),('camera',batch['teacher_batch'])]:
                ds = sample_batch[f'data_samples_{side}'][n]
                ref = refs[s][side]
                w,h = ref['size']
                assert ds.sample_id==s and ds.coco_image_id==ref['id'] and tuple(ds.ori_shape)==(h,w)
                ratio = min(640/w,640/h)
                nw,nh = int(w*ratio+.5),int(h*ratio+.5)
                assert tuple(ds.img_shape)==(nh,nw)
                x,y,bw,bh = ref['bbox']
                expected = torch.tensor([[x*nw/w,y*nh/h,(x+bw)*nw/w,(y+bh)*nh/h]])
                actual = ds.gt_instances.bboxes
                assert torch.allclose(actual,expected,rtol=0,atol=.0001), (s,side,actual,expected)
                assert ds.gt_instances.labels.tolist()==[ref['category']-1]
                record[side]=dict(**ref,loaded_label=ds.gt_instances.labels.item(),loaded_xyxy=actual[0].tolist())
            audited[s]=record
    assert set(audited)==set(members)
    save(ROOT/'loader-audit.json',[audited[s] for s in members])
    save(ROOT/'inputs.json',dict(members=members, val=sorted(val), train_recordings=sorted(rec), val_recordings=sorted(valrec),
        core_sha256=CORE_SHA, merged_sha256=MERGED_SHA, val_sha256=GT_SHA, audit_sha256=sha(ROOT/'loader-audit.json'),
        manifest_sha256={s:sha(folder/f'{s}-train.json') for s in DATA}, conflicts=len(conflicts), steps=len(loader)))
    print('Actual paired loader passed for 2077 members, including all 85 conflicts.')

if __name__ == '__main__':
    main()
