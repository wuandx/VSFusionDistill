"""Publish the Core420 COCO labels with unchanged Core210 ancestry."""
from collections import Counter
from select_review import CORE, HERE, SPLIT, fingerprint, load, write
from select_frames import DATA


def reviewed_box(im, old, points):
    x,y,w,h=old
    if points is None:
        return old,'边界不确定'
    left,top,right,bottom=points
    assert -23<=left<right<=123 and -23<=top<bottom<=123
    edges=(max(0,round(x+w*left/100)),max(0,round(y+h*top/100)),
           min(im['width'],round(x+w*right/100)),min(im['height'],round(y+h*bottom/100)))
    tolerance=(max(3,.05*w),max(3,.05*h))*2
    if any(abs(a-b)>limit for a,b,limit in zip(edges,(x,y,x+w,y+h),tolerance,strict=True)):
        return [edges[0],edges[1],edges[2]-edges[0],edges[3]-edges[1]],'修改'
    return old,'保留'


def main():
    core,selection,observations=load(CORE),load(HERE/'selection.json'),load(HERE/'observations.json')
    split=load(SPLIT)
    assert fingerprint(CORE)==selection['core210_sha256']
    assert fingerprint(SPLIT)==selection['split_sha256']==core['train2091_freeze_sha256']
    assert len(observations)==len(selection['rows'])==210
    sonar={r['image']['sample']:r for r in split['modalities']['sonar']['train']}
    camera={r['image']['sample']:r for r in split['modalities']['camera']['train']}
    original_images,original_annotations=core['images'],core['annotations']
    images,annotations=original_images.copy(),original_annotations.copy()
    decisions=[]
    for index,(row,points) in enumerate(zip(selection['rows'],observations,strict=True),1):
        sample,im,old=row['sample'],row['image'],row['old']
        native=sonar[sample]
        assert row['review_id']==index and native['image']==im and native['annotation']==old
        assert native['bytes']==row['sha256']==fingerprint(DATA/im['file_name'])
        pair=camera[sample]
        assert pair['image']['recording']==im['recording'] and pair['annotation']['category_id']==old['category_id']
        box,decision=reviewed_box(im,old['bbox'],points)
        x,y,w,h=box
        assert 0<=x<x+w<=im['width'] and 0<=y<y+h<=im['height']
        images.append({**im,'annotation_lineage':'assistant_core420_continuous_echo',
                       'assistant_review_status':decision})
        annotations.append({**old,'bbox':box,'area':w*h})
        decisions.append(dict(review_id=index,sample=sample,recording=row['rec'],category=old['category_id'],
                              echo_band=row['echo_band'],image_sha256=row['sha256'],previous=old['bbox'],
                              reviewed=box,status=decision))

    members={i['sample'] for i in images}
    ids={i['id'] for i in images}
    recordings=Counter(i['recording'] for i in images)
    assert len(members)==len(ids)==len({a['id'] for a in annotations})==len(annotations)==420
    assert {a['image_id'] for a in annotations}==ids
    assert images[:210]==original_images and annotations[:210]==original_annotations
    assert members<=set(split['membership']['train'])
    assert members.isdisjoint(set(split['membership']['val'])|set(split['membership']['holdout']))
    assert set(recordings).isdisjoint(r['image']['recording'] for r in split['modalities']['sonar']['val'])
    assert len(recordings)==25 and core['categories']
    classes=Counter(a['category_id'] for a in annotations)
    assert classes=={1:140,2:140,3:140}
    for i in original_images:
        assert fingerprint(DATA/i['file_name'])==sonar[i['sample']]['bytes']

    path=HERE/'train2091-core420.coco.json'
    write(path,dict(images=images,annotations=annotations,categories=core['categories'],
         core210_sha256=selection['core210_sha256'],train2091_freeze_sha256=selection['split_sha256']))
    counts=dict(Counter(d['status'] for d in decisions))
    write(HERE/'review.json',dict(added=210,counts=counts,rows=decisions))
    summary=dict(total=420,added=210,classes=dict(classes),recordings=dict(recordings),
                 new_echo_bands=dict(Counter(d['echo_band'] for d in decisions)),review_status=counts,
                 expanded_edges=sum(any(v<0 or v>100 for v in t) for t in observations if t),
                 new_at_least_8_original_frames=sum(r['min_frame_spacing']>=8 for r in selection['rows']),
                 core210_unchanged=True,core210_sha256=fingerprint(CORE),
                 split_sha256=fingerprint(SPLIT),output_sha256=fingerprint(path),
                 observations_sha256=fingerprint(HERE/'observations.json'))
    write(HERE/'verification.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main()
