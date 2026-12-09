"""Stream only the frozen validation data and requested completed checkpoint to local WSL."""
import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

LOCAL = Path.home()/'workspace/data/cmold-grid-origin'
SOURCE = Path('/root/wzl/sonar-ap50-flyby/sonar-data')
TRAIN = Path('/root/wzl/cmold-single-loss-2091')
GT_SHA = '9c9e0dad6d1dc3ed1a776cee98e46560d98f223d5ba1f5f4a33f1ab7e694b1b7'


def digest(path):
    with path.open('rb') as src:
        h = sha256()
        for block in iter(lambda:src.read(1<<20), b''):
            h.update(block)
        return h.hexdigest()


def pack(name, epoch):
    ledger = {}
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as archive:
        def add(path, relative, expected=None):
            assert relative not in ledger
            ledger[relative]=digest(path)
            if expected:
                assert ledger[relative]==expected
            archive.add(path, arcname=relative, recursive=False)
        def receipt(path, extra):
            raw=json.dumps(dict(files=ledger, **extra),indent=2).encode()
            item=tarfile.TarInfo(path)
            item.size=len(raw)
            archive.addfile(item,BytesIO(raw))
        if name=='data':
            hashes=json.loads((SOURCE/'files-sha256.json').read_bytes())
            ann='sonar-val-dataset.json'
            records=json.loads((SOURCE/ann).read_bytes())
            assert len(records)==725 and all(r['role']=='val' for r in records)
            add(SOURCE/ann,'data/'+ann,hashes[ann])
            add(SOURCE/'sonar-val-coco.json','data/sonar-val-coco.json',GT_SHA)
            for r in records:
                path=r['fp_sonar']
                assert (SOURCE/path).resolve().is_relative_to(SOURCE)
                assert hashes[path]==r['source_image_sha256']
                add(SOURCE/path,'data/'+path,hashes[path])
            receipt('data/receipt.json',dict(images=len(records)))
        else:
            assert re.fullmatch(r'(native|eq21)-[ac]-[01]',name) and epoch in (50,200)
            arm=TRAIN/name
            sub=next(d for d in sorted(arm.glob('attempt-*'),reverse=True) if (d/f'monitor_val_actual_raw_epoch{epoch:03d}/metrics.json').is_file())
            prefix=f'{name}/{epoch}/'
            if epoch==200:
                decision=json.loads((arm/'accepted.json').read_bytes())
                assert decision['attempt']==sub.name
            val=sub/f'monitor_val_actual_raw_epoch{epoch:03d}'
            assert json.loads((val/'metrics.json').read_bytes())['counts']['images']==725
            for infile,outfile in [(sub/'resolved_config.py','config.py'),(sub/f'epoch_{epoch}.pth','checkpoint.pth'),
                                    (val/'predictions.json','predictions.json'),(val/'metrics.json','metrics.json')]:
                add(infile,prefix+outfile)
            receipt(prefix+'receipt.json',dict(name=name,epoch=epoch,attempt=sub.name))


def unpack():
    LOCAL.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
        for member in archive:
            dst=LOCAL/member.name
            assert member.isfile() and dst.resolve().is_relative_to(LOCAL) and not dst.is_symlink()
            src=archive.extractfile(member)
            if dst.is_file():
                h=sha256()
                for chunk in iter(lambda:src.read(1<<20),b''): h.update(chunk)
                assert digest(dst)==h.hexdigest(),str(dst)
                continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            tmp=dst.with_suffix('.part')
            with tmp.open('wb') as out:
                for chunk in iter(lambda:src.read(1<<20),b''):out.write(chunk)
            assert tmp.stat().st_size==member.size
            tmp.replace(dst)
    assert member.name.endswith('/receipt.json')
    receipt=json.loads((LOCAL/member.name).read_bytes())
    assert all(digest(LOCAL/f)==v for f,v in receipt['files'].items())
    print('verified',member.name,len(receipt['files']))


def transfer(name,epoch):
    here=Path(__file__).resolve()
    root=here.parents[4]
    sys.path.insert(0,str(root/'tools/baselines'))
    from deploy_recording_repartition_5090 import CONFIG, HOST
    body=here.read_text(encoding='utf8').rsplit("if __name__ == '__main__':",1)[0]+f'\npack({name!r},{epoch!r})\n'
    enc=base64.b64encode(body.encode()).decode()
    cmd=f'wsl -d Ubuntu-22.04 -u root -e bash -lc "echo {enc} | base64 -d | python3 -B"'
    with subprocess.Popen(['ssh','-T','-F',str(CONFIG),HOST,cmd],stdout=subprocess.PIPE) as proc:
        subprocess.run(['wsl','-d','Ubuntu-22.04','-e','python3','-B',here.relative_to(root).as_posix(),'unpack'],
                       stdin=proc.stdout,cwd=root,check=True)
        assert proc.wait()==0


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('epoch',type=int,nargs='?',default=50)
    a=parser.parse_args()
    if a.name=='unpack':
        unpack()
    else:
        assert a.name=='data' or re.fullmatch(r'(native|eq21)-[ac]-[01]',a.name)
        transfer(a.name,a.epoch)
