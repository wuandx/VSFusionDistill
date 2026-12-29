"""Dual proxies for the seven-category RGBS50 sequence protocol."""
import torch
from torch import nn
from torchvision.ops import roi_align
from marine_debris_c2kd.model import cross_loss, receive, kendall

def attach(net, seed):
    if len(net.classes)!=7:
        raise ValueError("expected RGBS50 classes")
    device=next(net.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net.proxy=nn.Sequential(nn.Linear(3*net.channels,128),nn.ReLU(),nn.Linear(128,7)).to(device)

def remove(net, batch):
    net.eval()
    x=torch.stack([b.sonar.image for b in batch]).to(next(net.parameters()).device)
    with torch.no_grad():
        original=net(x)
        del net.proxy
        stripped=net(x)
        if not all(torch.equal(a,b) for lhs,rhs in zip(original,stripped,strict=True)
                   for a,b in zip(lhs,rhs,strict=True)):
            raise ValueError("proxy removal changed predictions")

def side(net, views):
    # Only observe this invocation of the same neck used by the native detector.
    features=[]
    hook=net.neck.register_forward_hook(lambda module,args,out: features.extend(out))
    try:
        det,main=net.detection(views,True)
    finally:
        hook.remove()
    if not main:
        return det,{},det*0
    keys,boxes=[],[]
    for i,view in views:
        keep=[j for j,p in enumerate(view.ids) if (i,p) in main]
        keys.extend((i,view.ids[j]) for j in keep)
        boxes.append(view.boxes[keep].to(det.device))
    pooled=[roi_align(f.float(),boxes,3,spatial_scale=1./s,sampling_ratio=2,
                      aligned=True).mean((2,3)) for f,s in zip(features,(8,16,32),strict=True)]
    q=net.proxy(torch.cat(pooled,1))
    z=torch.stack([main[key][0] for key in keys])
    local=(receive(q,z,1.)+receive(z,q,1.)).mean()/2
    return det,{key:(q[j],main[key][1]) for j,key in enumerate(keys)},local

def objective(student,teacher,batch,progress,coverage=None):
    if progress < .1:
        raise ValueError("use ordinary A0 during warmup")
    teacher.requires_grad_(True).train()
    student.train()
    n=sum(len(x.sonar.labels) for x in batch)
    ds,s,ls=side(student,[(i,x.sonar) for i,x in enumerate(batch)])
    optical=[(i,x.optical) for i,x in enumerate(batch) if x.optical is not None]
    dv=lv=kd=ds.new_zeros(())
    v={}
    if optical:
        dv,v,lv=side(teacher,optical)
    keys=sorted(s.keys() & v.keys())
    passed=0
    if coverage is not None:
        for x in batch:
            for label in x.sonar.labels.tolist():
                coverage.setdefault((x.recording,student.classes[label]),[0,0,0])[0]+=1
    if keys:
        a,b=[torch.stack([source[k][0] for k in keys]) for source in (s,v)]
        labels=torch.stack([s[k][1] for k in keys])
        if not torch.equal(labels,torch.stack([v[k][1] for k in keys])):
            raise ValueError("pair labels disagree")
        gate=kendall(a,b)>0
        kd,passed=cross_loss("M3",a,b,labels,n,selected=gate)
        if coverage is not None:
            for (i,_),lab,g in zip(keys,labels.tolist(),gate.tolist(),strict=True):
                counters=coverage[batch[i].recording,student.classes[lab]]
                counters[1]+=1
                counters[2]+=int(g)
    r=min(1.,(progress-.1)/.2)
    total=ds+dv+r*(.25*kd+.1*(ls+lv))
    return total,kd,dict(det_s=ds.item(),det_v=dv.item(),sonar_objects=n,paired=len(keys),
        passed=passed,ramp=r,kd=kd.item(),weighted_kd=.25*r*kd.item(),
        local_s=ls.item(),local_v=lv.item(),weighted_local=.1*r*(ls+lv).item())
