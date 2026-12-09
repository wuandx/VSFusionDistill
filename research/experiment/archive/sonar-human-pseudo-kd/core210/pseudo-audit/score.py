"""Join frozen review decisions to the artifact identities and score both arms."""
from collections import Counter, defaultdict
from statistics import median
from review import DRAW, EVIDENCE, HERE, KEY, MAIN, predictions, top
from infer import run, scope


def iou(a,b):
    x,y,w,h = a
    u,v,p,q = b
    overlap = max(0,min(x+w,u+p)-max(x,u)) * max(0,min(y+h,v+q)-max(y,v))
    return overlap / (w*h+p*q-overlap)


def labels(row, box):
    if box is None:
        return dict(state='no_box')
    gt = row['annotation']
    overlap = iou(gt['bbox'],box['bbox'])
    wrong = gt['category_id'] != box['category_id']
    return dict(state='accepted',category=box['category_id'],score=box['score'],iou=overlap,
                wrong=wrong,bbox=box['bbox'])


def valid(result, threshold):
    return result['state']=='accepted' and not result['wrong'] and result['iou']>=threshold


def counts(records, name):
    rows = [r[name] for r in records]
    accepted = [r for r in rows if r['state']=='accepted']
    scores90 = [r for r in accepted if r['score']>=.90]
    return dict(n=len(rows), accepted=len(accepted), no_box=len(rows)-len(accepted),
                wrong_class=sum(r['wrong'] for r in accepted), score90=len(scores90),
                wrong_class_score90=sum(r['wrong'] for r in scores90),
                accepted_iou_below50=sum(r['iou']<.50 for r in accepted),
                missed_at_iou50=len(rows)-sum(r['iou']>=.50 for r in accepted),
                iou50=sum(r['iou']>=.50 for r in accepted), iou75=sum(r['iou']>=.75 for r in accepted),
                correct_iou50=sum(valid(r,.50) for r in rows), correct_iou75=sum(valid(r,.75) for r in rows),
                median_iou=median(r['iou'] for r in accepted) if accepted else None)


def compare(rows, arms=MAIN):
    return dict(n=len(rows), arms={k:counts(rows,k) for k in arms},
                transitions={str(threshold):dict(Counter(
                    f'{int(valid(r[arms[0]],threshold))}{int(valid(r[arms[1]],threshold))}' for r in rows))
                    for threshold in (.50,.75)})


def adjudicate(draw, key, known, observations, arms=MAIN):
    readings = observations['rows']
    assert [r['id'] for r in readings] == [r['id'] for r in draw['rows']] == list(range(1,83))
    assert set(key['slots']) == {str(i) for i in range(1,83)}
    joined = []
    for frame, review in zip(draw['rows'],readings,strict=True):
        row = known[frame['sample']]
        order = key['slots'][str(frame['id'])]
        assert len(order) == 2 and set(order) == set(arms)
        item = dict(id=frame['id'], sample=frame['sample'], recording=frame['recording'],
                    stratum=frame['stratum'], category=row['category'], rgb_category=review['rgb_category'],
                    anonymous_order=order)
        if review.get('note'):
            item['note'] = review['note']
        for arm,code in zip(order,review['slots'],strict=True):
            assert code in observations['geometry_codes']
            result = row[arm]
            assert result['state']!='no_box' or code=='M'
            category_correct = (result['category']==review['rgb_category'] if result['state']=='accepted'
                                and review['rgb_category'] else None)
            item[arm] = dict(**result, geometry=code, rgb_class_correct=category_correct)
        joined.append(item)
    return joined


def visual_stats(rows, names=MAIN):
    # Treat model geometry fit and RGB category independently before joint acceptance.
    arms = {}
    for name in names:
        metrics = Counter(r[name]['geometry'] for r in rows)
        metrics.update(no_box=sum(r[name]['state']=='no_box' for r in rows),
                       wrong_rgb=sum(r[name]['rgb_class_correct'] is False for r in rows),
                       wrong_rgb90=sum(r[name]['rgb_class_correct'] is False and r[name]['score']>=.90 for r in rows),
                       fit_correct_rgb=sum(r[name]['geometry']=='F' and r[name]['rgb_class_correct'] is True for r in rows))
        arms[name] = dict(metrics)
    changes = Counter((r[names[0]]['geometry'],r[names[1]]['geometry']) for r in rows)
    return dict(n=len(rows), arms=arms, transitions={'→'.join(k):v for k,v in sorted(changes.items())},
                rgb_agrees_with_record=sum(r['category']==r['rgb_category'] for r in rows))


def main():
    samples, refs = scope()
    observations = HERE/'blind-observations.json'
    draw,key,review = run.read(DRAW),run.read(KEY),run.read(observations)
    assert key['draw_sha256']==run.sha(DRAW)
    assert set(draw['bands'])==set(samples)
    cams = {r['image']['sample']:r for r in run.read(run.SPLIT)['modalities']['camera']['train']}
    group = predictions()
    rows = []
    for sample in samples:
        r = refs[sample]
        im = r['image']
        category = r['annotation']['category_id']
        assert cams[sample]['image']['recording']==im['recording'] and cams[sample]['annotation']['category_id']==category
        row = dict(sample=sample, category=category, recording=im['recording'], band=draw['bands'][sample])
        row.update({arm:labels(r,top(r,group[arm].get(im['id'],()))) for arm in MAIN})
        rows.append(row)
    known = {r['sample']:r for r in rows}
    joined = adjudicate(draw,key,known,review)
    recordings = defaultdict(list)
    for row in rows:
        recordings[row['recording']].append(row)
    summary = dict(full=compare(rows), per_category={str(i):compare([r for r in rows if r['category']==i]) for i in (1,2,3)},
                   weak=compare([r for r in rows if r['band']=='weak']),
                   mortar_weak=compare([r for r in rows if r['band']=='weak' and r['category']==2]),
                   per_recording={k:compare(g) for k,g in sorted(recordings.items())},
                   sample=compare([known[d['sample']] for d in joined]),
                   visual=visual_stats(joined), visual_mortar=visual_stats([r for r in joined if r['category']==2]),
                   visual_weak=visual_stats([r for r in joined if r['stratum'] in ('weak','extra_mortar_weak')]),
                   visual_mortar_weak=visual_stats([r for r in joined if r['category']==2 and r['stratum'] in ('weak','extra_mortar_weak')]),
                   blind_draw_sha256=run.sha(DRAW), anonymous_key_sha256=run.sha(KEY),
                   blind_observation_sha256=run.sha(observations))
    run.save(HERE/'results.json',summary)
    run.save(HERE/'decoded-review.json',joined)
    run.save(EVIDENCE/'top1-ledger.json',rows)
    for key in ('full','per_category','weak','mortar_weak','sample','visual','visual_mortar','visual_weak','visual_mortar_weak'):
        print(key,summary[key],flush=True)


if __name__ == '__main__':
    main()
