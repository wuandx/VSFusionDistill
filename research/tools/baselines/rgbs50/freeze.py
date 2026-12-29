"""Repartition RGBS50 by shared images, combining annotations on identical frames."""
import csv,json,hashlib,collections
from pathlib import Path
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
root=Path(__file__).resolve().parents[3]
base=root/'DataSet/sources/rgbs50'
plan=root/'experiment/plans/rgbs50-c2kd/sequences.csv'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def assign(groups, buckets, cats, labels):
    # Keep 30/10/10 and seven classes. Minimize absolute share errors.
    g=len(groups)
    counts=[[len(x),len(b),sum(bool(p['sonar']['objects']) for p in b),
             sum(bool(p['optical']['objects']) for p in b),
             sum(p['paired'] for p in b)] +
            [sum(labels[k]==c for k in x) for c in cats] +
            [sum(obj['category']==c for p in b for obj in p['sonar']['objects']) for c in cats]
            for x,b in zip(groups,buckets)]
    matrix=np.array(counts).T
    m=len(matrix)-1
    n=g*3+m*3
    rows=[]
    def constrain(v,lo,hi):rows.append((v,lo,hi))
    for j in range(g):
        v=np.zeros(n);v[j:3*g:g]=1;constrain(v,1,1)
    for i,quota in enumerate([30,10,10]):
        for j,metric in enumerate(matrix):
            v=np.zeros(n);v[i*g:i*g+g]=metric
            if j==0:constrain(v,quota,quota);continue
            if j>=5:constrain(v.copy(),1,np.inf)
            v/=metric.sum()
            target=quota/50
            for sign in [-1,1]:
                w=sign*v; w[3*g+i*m+j-1]=-1
                constrain(w,-np.inf,sign*target)
    A,lo,hi=zip(*rows)
    weights=[3,4,2,3]+[.25]*7+[.45]*7
    sol=milp(np.r_[np.zeros(g*3),weights*3],integrality=np.r_[np.ones(g*3),np.zeros(m*3)],
             bounds=Bounds(0,1),constraints=LinearConstraint(np.stack(A),lo,hi),
             options=dict(time_limit=15,mip_rel_gap=.01))
    if sol.x is None:raise RuntimeError(sol.message)
    print(sol.message,sol.fun)
    return [['train','val','test'][i] for i in sol.x[:3*g].reshape(3,g).argmax(0)]

def freeze():
    assert not (base/'freeze.json').exists()
    rows=list(csv.DictReader(plan.open()))
    labels={r['sequence']:r['category'] for r in rows}
    cats=list(dict.fromkeys(labels.values()))
    assert len(labels)==50 and len(cats)==7
    forbidden=set(json.loads((base/'warnings.json').read_text()))
    seen={};components={s:{s} for s in labels}
    peers=collections.defaultdict(set);pairs=collections.defaultdict(list)
    links=collections.Counter()
    for seq in labels:
        inv=json.loads((base/'frames'/seq/'inventory.json').read_text())
        for num,pair in inv.items():
            hashes=tuple(pair[s]['sha256'] for s in ('sonar','light'))
            for h in hashes:
                other=seen.setdefault(h,seq)
                if seq!=other:
                    links[other+' '+seq]+=1
                    group=components[seq]|components[other]
                    for k in group:components[k]=group
                peers[h].add(hashes)
            pairs[hashes].append((seq,num,pair))
    groups=sorted({tuple(sorted(g)) for g in components.values()})
    loc={k:i for i,group in enumerate(groups) for k in group}
    buckets=[[] for g in groups];excluded=[]
    for hashes,items in pairs.items():
        ids=[s+'/'+j for s,j,_ in items]
        seq,num,pair=items[0]
        if any(len(peers[h])!=1 for h in hashes):
            excluded.append(['ambiguous',ids]);continue
        if any(v['image'] in forbidden or v['clipped'] for _,_,p in items for v in p.values()):
            excluded.append(['decoder_or_bounds',ids]);continue
        sample=dict(sample_id=ids[0],sources=ids,recording=f'group-{loc[seq]:02d}')
        for key,side in [('sonar','sonar'),('optical','light')]:
            obs=[]
            for k,j,p in items:
                if p[side]['rect']:
                    obj=dict(category=labels[k],pair_id=k+'/'+j,xyxy=p[side]['rect'])
                    if not any(x['xyxy']==obj['xyxy'] and x['category']==obj['category'] for x in obs):
                        obs.append(obj)
            x=pair[side]
            sample[key]=dict(image=x['image'],sha256=x['sha256'],objects=obs)
        sample['paired']=len(set(x['pair_id'] for x in sample['sonar']['objects']) &
                             set(x['pair_id'] for x in sample['optical']['objects']))
        buckets[loc[seq]].append(sample)
    roles=assign(groups,buckets,cats,labels)
    output=collections.defaultdict(list)
    stats=collections.defaultdict(collections.Counter)
    index={}
    used={}
    for i,(g,role) in enumerate(zip(groups,roles)):
        index[f'group-{i:02d}']=dict(split=role,sequences=g)
        stat=stats[role];stat['sequences']+=len(g);stat['groups']+=1
        for row in buckets[i]:
            for key in ('sonar','optical'):
                assert used.setdefault(row[key]['sha256'],role)==role
            output[role+'-all'].append(row)
            s,v=row['sonar']['objects'],row['optical']['objects']
            stat['frames']+=1;stat['sonar_frames']+=bool(s);stat['optical_frames']+=bool(v)
            stat['sonar_objects']+=len(s);stat['paired_objects']+=row['paired']
            stat['paired_frames']+=bool(row['paired'])
            if s:output[role].append(dict(row,optical=row['optical'] if role=='train' and row['paired'] else None))
            if v and role!='test':output[role+'-camera'].append(dict(row,sonar=row['optical'],optical=None))
    print(stats,collections.Counter(k for k,_ in excluded))
    files={}
    for key,items in output.items():
        if not key.endswith('-all'):
            assert {o['category'] for x in items for o in x['sonar']['objects']}==set(cats)
        path=base/(key+'.jsonl')
        with path.open('w',encoding='utf-8',newline='\n') as f:
            for x in items:f.write(json.dumps(x,separators=(',',':'))+'\n')
        files[key]=dict(count=len(items),sha256=sha(path))
    for name,value in [('groups',index),('exclusions',excluded),('links',links)]:
        (base/(name+'.json')).write_text(json.dumps(value,indent=2))
    manifest=dict(original_plan=sha(plan),classes=cats,stats=stats,files=files,group_hash=sha(base/'groups.json'),
                  distinct_pairs=len(pairs),excluded_pairs=len(excluded),cross_split_collisions=0,
                  exclusions=['octahedron6/1183','connected_polyhedron2/426'],
                  patch='connected_polyhedron5 black sonar')
    (base/'freeze.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':freeze()
