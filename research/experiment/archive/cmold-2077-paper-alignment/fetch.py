"""Copy only this experiment's evidence from WSL to the workflow archive."""
import base64
from io import BytesIO
import tarfile
import sys
from remote import HERE, REMOTE, bash

def fetch(paths):
    import shlex
    names = ' '.join(shlex.quote(str(p)) for p in paths)
    encoded=bash(f'cd {REMOTE}\ntar czf - -- {names} | base64 -w0')
    with tarfile.open(fileobj=BytesIO(base64.b64decode(encoded)),mode='r:gz') as archive:
        for entry in archive:
            if entry.isdir():
                continue
            dest=(HERE/'evidence'/entry.name).resolve()
            assert entry.isfile() and dest.is_relative_to(HERE/'evidence')
            dest.parent.mkdir(parents=True,exist_ok=True)
            payload=archive.extractfile(entry).read()
            if dest.exists():
                assert dest.read_bytes()==payload, dest
            else:
                tmp=dest.with_suffix('.tmp')
                tmp.write_bytes(payload)
                tmp.replace(dest)

if __name__=='__main__':
    fetch(sys.argv[1:])
