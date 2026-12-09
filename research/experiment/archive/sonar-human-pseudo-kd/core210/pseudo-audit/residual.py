"""Create post-unblinding sheets showing unexpected bomb or class failures."""
import argparse
from pathlib import Path
from PIL import Image
from infer import scope, run
from review import EVIDENCE, panel, camera_panel


def main(out):
    _, refs = scope()
    cams = {r['image']['sample']:r for r in run.read(run.SPLIT)['modalities']['camera']['train']}
    rows = run.read(EVIDENCE/'top1-ledger.json')
    failures = [r for r in rows if r['category']==1 and r['core210'].get('iou',0)<.50]
    wrong = [r for r in rows if r['core210'].get('wrong')]
    assert len(failures)==23 and len(wrong)==6
    out.mkdir(parents=True,exist_ok=True)
    for first in range(0,len(failures),10):
        sheet = Image.new('RGB',(1250,514),'#1b1c20')
        for index,row in enumerate(failures[first:first+10]):
            sample = row['sample']
            preds = [row[k] if row[k]['state']=='accepted' else None for k in ('core86','core210')]
            panel(dict(id=first+index+1),refs[sample],preds,
                  (index%5*250,index//5*257),sheet,show_ref=True)
        sheet.save(out/f'bomb-{first+1:02d}.png')
    sheet = Image.new('RGB',(1092,143),'#1b1c20')
    for i,row in enumerate(wrong):
        camera_panel(dict(id=i+1),cams[row['sample']],(i*182,0),sheet)
    sheet.save(out/'wrong-classes.png')
    run.save(out/'ids.json',dict(bomb=[r['sample'] for r in failures],categories=[r['sample'] for r in wrong]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
