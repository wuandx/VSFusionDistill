from pathlib import Path
import sys,json
from hashlib import sha256
OUT=Path(__file__).resolve().parent
EXP=OUT.parent
sys.path.insert(0,str(EXP))
from prepare import DATA,read,write

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def main():
    source=DATA/'sonar_val_coco.json'
    old=read(source)
    recordings=read(DATA/'recordings.json')
    images=[i for i in old['images'] if not recordings[i['recording']]['original_research_held_out']]
    samples={i['sample'] for i in images};ids={i['id'] for i in images}
    annotations=[a for a in old['annotations'] if a['image_id'] in ids]
    fingerprints={}
    for line in (DATA/'pairs.jsonl').open(encoding='utf8'):
        p=json.loads(line)
        if p['sample'] in samples:
            assert p['role']=='val'
            fingerprints[p['sample']]=p['sonar']['file_sha256']
    assert len(ids)==len(images)==len(samples)==len(annotations)==len(fingerprints)==725
    for i in images:assert digest(DATA/i['file_name'])==fingerprints[i['sample']]
    ref=read(EXP/'continuous-echo-53/continuous-echo-53-v1.coco.json')
    locked={i['sample'] for i in ref['images']}
    freeze=read(EXP/'freeze.json')
    train_recs={freeze['rows'][s]['rec'] for s in freeze['train']}
    val_recs={i['recording'] for i in images}
    assert not (train_recs & val_recs) and len(val_recs)==9
    assert locked<=set(freeze['val'])<=samples and len(samples-locked)==672
    write(OUT/'old-725.coco.json',dict(images=images,annotations=annotations,categories=old['categories']))
    write(OUT/'members.json',dict(original_sha256=digest(source),prior53=sorted(locked),new672=sorted(samples-locked),hashes=fingerprints))

if __name__=='__main__':main()
