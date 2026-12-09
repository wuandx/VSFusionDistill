from audit import OUT, read, write
from hashlib import sha256
from math import isclose

def decompose(v):
    existing,cl,box,mixed=v
    c0=cl-existing
    c1=mixed-box
    b0=box-existing
    b1=mixed-cl
    cls=(c0+c1)/2
    geom=(b0+b1)/2
    assert isclose(cls+geom,mixed-existing,abs_tol=1e-9)
    assert isclose(c1-c0,b1-b0,abs_tol=1e-9)
    return dict(existing=existing,pseudo_class=cl,pseudo_box=box,mixed=mixed,
                class_on_old_box=c0,class_on_pseudo_box=c1,
                box_on_old_class=b0,box_on_pseudo_class=b1,interaction=c1-c0,
                class_contribution=cls,box_contribution=geom,total=mixed-existing)

def main():
    record=read(OUT/"scores.json")
    assert record["protocol"]==sha256((OUT/"protocol.md").read_bytes()).hexdigest()
    for n,h in read(OUT/"audit-lock.json").items():
        assert sha256((OUT/n).read_bytes()).hexdigest()==h
    result={}
    for ref in ("old","v1"):
        result[ref]={}
        for seed in (0,1):
            result[ref][seed]={}
            for metric in ("mAP","AP50","AP75","AP90"):
                v=[100*record["scores"][f"{kind}-a-{seed}"][ref][metric]
                   for kind in ("existing","pseudo-class","pseudo-box","mixed")]
                result[ref][seed][metric]=decompose(v)
    write(OUT/"effects.json",result)

if __name__=="__main__":main()

