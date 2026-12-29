"""Synthetic CPU four-arm smoke and M4 resume regression."""
import tempfile, logging, json
from pathlib import Path
import torch
from mmengine.logging import MMLogger
from marine_debris_c2kd.train import fit,Config
from marine_debris_c2kd.demo import generate
from marine_debris_c2kd.model import LitterDetector
from marine_debris_c2kd.data import LitterPairs
from marine_debris_c2kd.evaluation import write_json
from . import dual

def check():
    torch.set_num_threads(2)
    MMLogger.get_current_instance().setLevel(logging.WARNING)
    cls=('bottle','can','bag','net','sim5','sim6','sim7')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        train=generate(d,'train',12,101)
        val=generate(d,'val',6,102)
        data=LitterPairs(train,cls,128)
        torch.manual_seed(11)
        s,t=LitterDetector(cls),LitterDetector(cls)
        dual.attach(s,11011); dual.attach(t,22011)
        batch=[data[i] for i in range(len(data))]
        loss,kd,info=dual.objective(s,t,batch,.6)
        assert info['passed']>0 and info['local_v']>0 and info['local_s']>0
        for net in (s,t):
            grad=torch.autograd.grad(kd,net.proxy[-1].weight,retain_graph=True)[0]
            assert grad.norm()>0
        loss.backward()
        for net in (s,t):
            assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        for row in batch:row.optical=None
        loss,kd,nopair=dual.objective(s,t,batch,.6)
        assert kd.item()==0 and torch.isfinite(loss)
        summaries={}
        for arm in ('A0','M1','M3','M4'):
            cfg=Config(arm,cls,size=128,epochs=2,batch=4,seed=11,lr=.0001,synthetic=True)
            result=fit(cfg,train,val,d/arm)
            assert result['predictions_equal_after_reload'] and result['diagnostic_only']['predictions']
            summaries[arm]=result
            print(arm,'passed')
        assert len({r['initial'] for r in summaries.values()})==1
        assert len({r['state_sha256'] for r in summaries.values()})==4
        fit(cfg,train,val,d/'resume',pause_after=1)
        resume=fit(cfg,train,val,d/'resume',resume=True)
        for k in ['state_sha256','teacher_end','primary','diagnostic_only']:
            assert result[k]==resume[k]
        write_json(Path('../../runs/rgbs50-c2kd/synthetic.json'),dict(arms=summaries,gradients=info,resume=True))
        print('M4 resume passed')

if __name__=='__main__':check()
