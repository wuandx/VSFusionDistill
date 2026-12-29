"""Independently re-read all derived images. Record JPEG decoder diagnostics by member."""
from pathlib import Path
import sys,os,json,subprocess,tempfile,hashlib
import concurrent.futures as cf
base=Path(__file__).resolve().parents[3]/'DataSet/sources/rgbs50'
def check(folder):
    import cv2,numpy as np
    for pair in json.loads((folder/'inventory.json').read_text()).values():
        for entry in pair.values():
            file=entry['image']
            buf=(base/file).read_bytes()
            assert hashlib.sha256(buf).hexdigest()==entry['sha256']
            os.write(2,('@'+file+'\n').encode())
            img=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
            assert list(img.shape[1::-1])==entry['wh']
def audit(folder):
    result=subprocess.run([sys.executable,'-B',__file__,str(folder)],stderr=subprocess.PIPE)
    errors={}
    for line in result.stderr.decode(errors='replace').splitlines():
        if line.startswith('@'):file=line[1:]
        elif line.strip():errors[file]=line
    if result.returncode:raise RuntimeError(result.stderr[-500:])
    return errors
if __name__=='__main__':
    if len(sys.argv)>1:check(Path(sys.argv[1]))
    else:
        errors={}
        with cf.ThreadPoolExecutor(7) as pool:
            for r in pool.map(audit,sorted((base/'frames').iterdir())):errors.update(r)
        (base/'warnings.json').write_text(json.dumps(errors,indent=2))
        print(len(errors),list(errors.items())[:3])
