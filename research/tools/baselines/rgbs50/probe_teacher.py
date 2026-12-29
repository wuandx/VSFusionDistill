"""Read-only paired GT diagnostic, not detection accuracy."""
import random
from collections import Counter,defaultdict
from rgbs50.run import OUT,DATA,load_detector,torch,cv2,LitterPairs,MMLogger,logging,write_json

@torch.no_grad()
def probe(net,split):
    data=LitterPairs(DATA/(split+'-all.jsonl'),net.classes,input_format='bgr255')
    pool=defaultdict(list)
    for i,r in enumerate(data.rows):
        ids={a['pair_id'] for a in r['sonar']['objects']}
        for a in r['optical']['objects']:
            if a['pair_id'] in ids:
                pool[a['category']].append((i,a['pair_id']))
    result={}
    rng=random.Random(20261214)
    for name in net.classes:
        selected=rng.sample(pool[name],50)
        counts=Counter()
        for start in range(0,len(selected),5):
            batch=selected[start:start+5]
            _,z=net.detection([(i,data._view(data.rows[i]['optical'],False)) for i,_ in batch],True)
            for key in batch:
                if key not in z:
                    counts['no_match']+=1
                else:
                    scores,label=z[key]
                    assert net.classes[label.item()]==name
                    counts[net.classes[scores.argmax().item()]]+=1
        result[name]=dict(correct=counts[name],predictions=dict(counts))
        print(split,name,counts[name],counts)
    return result

if __name__=='__main__':
    cv2.setNumThreads(1)
    MMLogger.get_current_instance().setLevel(logging.WARNING)
    net,_=load_detector(OUT/'teacher/optical.pt','cuda')
    net.eval()
    net.bf16=True
    write_json(OUT/'paired-teacher-probe.json',{s:probe(net,s) for s in ('train','val')})
