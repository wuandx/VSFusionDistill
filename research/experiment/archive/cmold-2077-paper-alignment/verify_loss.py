"""Independently reconstruct each term on eight frozen training pairs."""
from pathlib import Path
import torch
from mmengine.dataset import pseudo_collate
from mmengine.runner import Runner
from mmdet.registry import MODELS
from aodet.torch_load_compat import trusted_torch_load
from common import *
from objective import PaperHard, PairedKD

def load_net(meta):
    weight = Path(meta['weights'])
    assert sha(weight)==meta['raw_sha256']
    model = MODELS.build(Config.fromfile(meta['config'],import_custom_modules=False).model)
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    return model.cuda()

def ranked(outputs,samples):
    cls, _, obj = outputs
    selected=[]
    for n,sample in enumerate(samples):
        h,w=sample.img_shape
        oo,cc=[],[]
        for step,oo_map,cc_map in zip((8,16,32),obj,cls,strict=True):
            height,width=oo_map.shape[-2:]
            assert (height*step,width*step)==(640,640)
            yy,xx=torch.meshgrid(torch.arange(height,device=oo_map.device),torch.arange(width,device=oo_map.device),indexing='ij')
            raw=oo_map[n,0]
            keep=((yy+.5)*step<h)&((xx+.5)*step<w)&(raw.detach().sigmoid()>=.10)
            oo.append(raw[keep])
            cc.append(cc_map[n].permute(1,2,0)[keep])
        o,c=torch.cat(oo),torch.cat(cc)
        scores=o.detach().sigmoid().cpu().tolist()
        order=sorted(range(len(o)),key=lambda j:-scores[j])
        selected.append((o[order],c[order]))
    return selected

def main():
    template('c')
    inputs=read(ROOT/'inputs.json')
    audit=read(ROOT/'loader-audit.json')
    # Freeze one conflict and one original per available class, then fill in source order.
    ids=[]
    for conflict in (True,False):
        for cat in (1,2,3):
            ids.extend(next(([r['sample']] for r in audit if r['conflict']==conflict and r['sonar']['category']==cat),[]))
    ids=list(dict.fromkeys(ids+inputs['members']))[:8]
    ds=Runner.build_dataloader(train_spec('c'),seed=0).dataset
    idx={r['sample_id']:n for n,r in enumerate(ds.data_list)}
    batch=pseudo_collate([ds[idx[s]] for s in ids])
    teacher_batch=batch.pop('teacher_batch')
    tmeta,smeta=read(ROOT/'camera/complete.json'),read(ROOT/'finetune/complete.json')
    with trusted_torch_load():
        teacher=load_net(tmeta).eval().requires_grad_(False)
        student=load_net(smeta).train()
    head=student.uncoupled_sonar_head
    PaperHard.install(head)
    entries,outputs={},{}
    def remember(tag):
        def hook(mod,args,value):
            entries[tag]=args
        return hook
    for key in ('obj','cls','bbox'):
        getattr(head,'loss_'+key).register_forward_hook(remember(key))
    def capture(tag):
        def hook(mod,args,result):
            outputs[tag]=result
        return hook
    head.register_forward_hook(capture('s'))
    teacher.camera_head.register_forward_hook(capture('t'))
    kd=PairedKD(teacher,ROOT)
    target=kd.teacher_forward(teacher_batch,ids)
    pack=student.data_preprocessor(batch,training=True)
    hard,chosen=kd.kd_detection(student,student.loss,pack['inputs'],pack['data_samples'])
    actual={k.split('/')[-1]:v for k,v in hard.items()}
    assert set(actual)=={'loss_obj','loss_cls','loss_bbox'}
    soft=kd.branch_responses(chosen,[target])
    actual.update(soft_obj=soft['kd/loss_obj'],soft_cls=soft['kd/loss_cls'])
    samples=pack['data_samples']['sonar']
    obj,mask=entries['obj']
    cls,labels=entries['cls']
    box,gtbox=entries['bbox']
    mask=mask.reshape(8,-1)
    npos=int(mask.sum())
    assert mask.shape==(8,8400) and npos==len(cls)==len(box)
    cats=torch.cat([s.gt_instances.labels.expand(int(m.sum())) for s,m in zip(samples,mask,strict=True)])
    gt=torch.cat([s.gt_instances.bboxes.expand(int(m.sum()),4) for s,m in zip(samples,mask,strict=True)])
    onehot=(torch.arange(3,device=cats.device)[None,:]==cats[:,None])
    assert torch.equal(labels,onehot.to(labels)) and torch.equal(gt,gtbox)
    def bce(logits,targets):
        x=logits.double()
        return torch.logaddexp(torch.zeros_like(x),x)-x*targets
    b,g=box.double(),gt.double()
    inter=(torch.minimum(b[:,2:],g[:,2:])-torch.maximum(b[:,:2],g[:,:2])).clamp_min(0).prod(1)
    union=(b[:,2:]-b[:,:2]).prod(1)+(g[:,2:]-g[:,:2]).prod(1)-inter
    expected=dict(loss_obj=bce(obj,mask.reshape_as(obj)).mean(),loss_cls=bce(cls,onehot).sum()/npos,
                  loss_bbox=(1-inter/union).mean())
    sr=ranked(outputs['s'],samples)
    tsamples=teacher.data_preprocessor(teacher_batch,training=False)['data_samples']['camera']
    tr=ranked(outputs['t'],tsamples)
    soft_obj=obj.sum()*0
    soft_cls=cls.sum()*0
    pairs=[]
    for n,((so,sc),(to,tc)) in enumerate(zip(sr,tr,strict=True)):
        for ranked_pair,native in (((so,sc),chosen),((to,tc),target)):
            o,c=ranked_pair
            assert int(native[2][n])==len(o) and torch.equal(o,native[0][n,:len(o)]) and torch.equal(c,native[1][n,:len(o)])
        k=min(len(so),len(to))
        pairs.append(k)
        if k:
            soft_obj=soft_obj+((so[:k].double().sigmoid()-to[:k].double().sigmoid())**2).mean()*.5/8
            p=(tc[:k].double()/2).softmax(-1)
            q=(sc[:k].double()/2).softmax(-1)
            soft_cls=soft_cls+(p*(p.log()-q.log())).sum(1).mean()*(.5*4/8)
    assert sum(pairs)>0 and not target[0].requires_grad and not target[1].requires_grad
    expected.update(soft_cls=soft_cls,soft_obj=soft_obj)
    actual['total']=sum(actual.values())
    expected['total']=sum(expected.values())
    tensors=tuple(tensor for scale_list in outputs['s'] for tensor in scale_list)
    checks={}
    for k,a in actual.items():
        v=expected[k]
        torch.testing.assert_close(a.double(),v,atol=2e-6,rtol=2e-5)
        ga=torch.autograd.grad(a,tensors,retain_graph=True,allow_unused=True)
        ge=torch.autograd.grad(v,tensors,retain_graph=True,allow_unused=True)
        error=0.
        for x,y,t in zip(ga,ge,tensors,strict=True):
            x=torch.zeros_like(t) if x is None else x
            y=torch.zeros_like(t) if y is None else y
            torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-4)
            error=max(error,(x-y).abs().max().item())
        checks[k]=dict(actual=a.item(),reference=v.item(),max_abs_gradient_error=error)
    save(ROOT/'fixed-batch.json',dict(samples=ids,positive_cells=npos,all_cells=mask.numel(),pairs=pairs,
        loss=checks,student_sha256=smeta['raw_sha256'],teacher_sha256=tmeta['raw_sha256'],
        objective_sha256=sha(ROOT/'objective.py'), verifier_sha256=sha(Path(__file__))))
    print('All five terms, combined loss, and gradients verified.')

if __name__=='__main__':
    main()
