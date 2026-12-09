"""Move the frozen experiment to local WSL. Check each image before reusing it."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
EV=HERE/'evidence'
WORK=Path.home()/'workspace/data/cmold-2077-paper-alignment'
DATA=PROJECT/'DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2'
FREEZE=PROJECT/'runs/sonar-teacher-cmold-2655/ap50-followup/flyby/freeze.json'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_file():
        assert sha(src)==sha(dst), dst
    else:
        tmp=dst.with_suffix('.copying')
        shutil.copyfile(src,tmp)
        tmp.replace(dst)

def main():
    for n in ('inputs.json','loader-audit.json','data/sonar-train.json','data/camera-train.json'):
        copy(EV/n,WORK/n)
    for src in (EV/'local-source').rglob('*.py'):
        copy(src,WORK/'source'/src.relative_to(EV/'local-source'))
    for src in (EV/'local-source').rglob('*.json'):
        copy(src,WORK/'source'/src.relative_to(EV/'local-source'))
    assert sha(FREEZE)=='a19150531a37cbaec8f005f31d59154e4db923a0344fff92c1eef51438b37be5'
    frozen=read(FREEZE)
    inputs=read(WORK/'inputs.json')
    assert sha(WORK/'loader-audit.json')==inputs['audit_sha256']
    for side,vbase in [('camera','camera-teacher/data'),('sonar','sonar-data')]:
        train=WORK/'data'/f'{side}-train.json'
        assert sha(train)==inputs['manifest_sha256'][side]
        val=WORK/'source'/vbase/f'{side}-val-dataset.json'
        for role,manifest in [('train',train),('val',val)]:
            rows=read(manifest)
            refs={r['image']['sample']:r for r in frozen['modalities'][side][role]}
            samples=[r['sample_id'] for r in rows]
            assert len(samples)==len(set(samples)) and set(samples)==set(inputs['members' if role=='train' else 'val'])
            for row in rows:
                r=refs[row['sample_id']]
                dest=manifest.parent/row['fp_'+side]
                copy(DATA/r['image']['file_name'],dest)
                assert sha(dest)==r['bytes']==row['source_image_sha256']
    assert sha(WORK/'source/sonar-data/sonar-val-coco.json')==inputs['val_sha256']
    meta=read(EV/'finetune/complete.json')
    for name in ('raw.pth','config.py'):
        copy(EV/'finetune/attempt-01'/name,WORK/'finetune/attempt-01'/name)
    raw=WORK/'finetune/attempt-01/raw.pth'
    assert sha(raw)==meta['raw_sha256']=='3655648ffc6ed4a9258e008e12f6c15f57ac7790d5cd16fbe03050298efac30e'
    meta.update(weights=str(raw), config=str(raw.parent/'config.py'))
    (WORK/'finetune/complete.json').write_text(json.dumps(meta,indent=2)+'\n')
    for attempt in ('attempt-01','attempt-02'):
        for name in ('initial.json','orders.jsonl'):
            copy(EV/'camera'/attempt/name,WORK/'camera'/attempt/name)
    print('Verified two modalities for all 2077 train and 725 validation pairs, plus the accepted fine-tuned state.',flush=True)

if __name__=='__main__':
    main()
