"""Transfer only the preregistered development images and existing optimizer checkpoints."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def pack():
    source = Path('/root/wzl/sonar-ap50-flyby')
    experiments = Path('/root/wzl/cmold-gap-2091')
    read = lambda p: json.loads(p.read_bytes())
    membership = read(source/'freeze.json')['membership']
    old = read(experiments/'rank-localization-050.json')
    ledger, picked = {}, {}
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as z:
        def file(path, name, expected=None):
            ledger[name] = digest(path)
            if expected:
                assert ledger[name] == expected, name
            z.add(path, arcname=name, recursive=False)
        def jsonfile(name, value, record=True):
            payload = (json.dumps(value, indent=2)+'\n').encode()
            if record:
                ledger[name] = sha256(payload).hexdigest()
            meta = tarfile.TarInfo(name)
            meta.size = len(payload)
            z.addfile(meta, BytesIO(payload))
        for role in ('train','val'):
            base = source/'sonar-data'
            data = read(base/f'sonar-{role}-dataset.json')
            locs = read(base/'files-sha256.json')
            assert [r['sample_id'] for r in data] == membership[role]
            key = lambda r: sha256(r['sample_id'].encode()).digest()
            if role == 'train':
                data = sorted(data,key=key)[:24]
            else:
                byrec = defaultdict(list)
                for row in data: byrec[row['recording']].append(row)
                assert len(byrec)==9
                data = [r for rec in sorted(byrec) for r in sorted(byrec[rec],key=key)[:8]]
            picked[role]=[r['sample_id'] for r in data]
            for row in data:
                path = row['fp_sonar']
                assert row['role']==role and row['source_image_sha256']==locs[path] and (base/path).resolve().is_relative_to(base)
                file(base/path, 'sonar-data/'+path, locs[path])
            jsonfile('sonar-data/'+role+'.json',data)
        base = source/'camera-teacher/data'
        camera = {r['sample_id']:r for r in read(base/'camera-train-dataset.json')}
        locs = read(base/'files-sha256.json')
        rows = [camera[name] for name in picked['train']]
        for row in rows:
            path=row['fp_camera']
            assert row['role']=='train' and (base/path).resolve().is_relative_to(base)
            file(base/path, 'camera-data/'+path, locs[path])
        jsonfile('camera-data/train.json',rows)
        teacher = source/'camera-teacher/train'
        file(teacher/'raw_epoch_50.pth','teacher/raw.pth', old['teacher_sha256'])
        file(teacher/'resolved_config.py','teacher/config.py')
        for arm in ('a','c'):
            name='full-native-'+arm+'-0'
            file(experiments/name/'epoch_50.pth',arm+'/checkpoint.pth',old['checkpoint_sha256'][name])
            file(experiments/name/'resolved_config.py',arm+'/config.py')
        jsonfile('receipt.json',dict(sha256=ledger,membership=picked),False)


def unpack():
    work=Path.home()/'workspace/data/cmold-native-one-step'
    work.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as z:
        for member in z:
            path=work/member.name
            assert member.isfile() and path.resolve().is_relative_to(work) and not path.is_symlink()
            stream=z.extractfile(member)
            if path.is_file():
                h=sha256()
                for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
                assert h.hexdigest()==digest(path)
                continue
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as dst:
                for b in iter(lambda:stream.read(1<<20),b''):dst.write(b)
            assert tmp.stat().st_size==member.size
            tmp.replace(path)
    receipt=json.loads((work/'receipt.json').read_bytes())
    for name,h in receipt['sha256'].items():assert digest(work/name)==h
    print('verified',len(receipt['sha256']),'files',flush=True)


def transfer():
    import base64,subprocess
    here=Path(__file__).resolve()
    root=here.parents[4]
    sys.path.insert(0,str(root/'tools/baselines'))
    from deploy_recording_repartition_5090 import CONFIG,HOST
    # Execute the same source on the remote host without creating a remote script.
    code=here.read_bytes().replace(b"if __name__=='__main__':", b"if False:")
    body=code.decode()+"\npack()\n"
    encoded=base64.b64encode(body.encode()).decode()
    command=f'wsl -d Ubuntu-22.04 -u root -e bash -lc "echo {encoded} | base64 -d | python3 -B"'
    with subprocess.Popen(['ssh','-T','-F',str(CONFIG),HOST,command],stdout=subprocess.PIPE) as proc:
        subprocess.run(['wsl','-d','Ubuntu-22.04','-e','python3','-B',here.relative_to(root).as_posix(),'unpack'],
                       cwd=root,stdin=proc.stdout,check=True)
        assert proc.wait()==0


if __name__=='__main__':
    {'unpack':unpack,'transfer':transfer}[sys.argv[1]]()
