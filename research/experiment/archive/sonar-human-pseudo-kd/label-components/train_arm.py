import sys
from pathlib import Path
OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
import local_worker as worker

def main():
    kind, seed = sys.argv[1], int(sys.argv[2])
    assert kind in ("pseudo-class","pseudo-box") and seed in (0,1)
    selected = worker.read(worker.HERE / "pseudo-final.json")
    members = selected["members"]
    assert len(members) == 382
    core = set(worker.F["core"])
    labels = {}
    for s in members:
        row = worker.F["rows"][s]
        box, cat = selected["labels"][s]
        old = [row["sonar"]["box"],row["cat"]]
        if s in core:
            assert [box,cat] == old
        labels[s] = [old[0],cat] if kind=="pseudo-class" else [box,old[1]]
    assert sum(v[1]!=worker.F["rows"][s]["cat"] for s,v in labels.items()) == (8 if kind=="pseudo-class" else 0)
    worker.train(f"{kind}-a-{seed}","a",seed,members,labels)

if __name__ == "__main__":
    main()

