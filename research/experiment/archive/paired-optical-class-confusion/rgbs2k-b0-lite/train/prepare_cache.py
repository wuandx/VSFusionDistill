"""Create a lossless cache of the exact 640-scale BGR inputs; verify all source hashes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tarfile

import cv2
import numpy as np


def build(data, source, cache, archive):
    cv2.setNumThreads(0)
    hashes=json.loads((data/'input-hashes.json').read_bytes())
    members=[]
    for split in ['train','val']:
        for modality in ['camera','sonar']:
            annotations=json.loads((data/f'{modality}-{split}.json').read_bytes())
            for img in annotations['images']:
                members.append((modality,img))
    def process(item):
        mod,info=item
        filename=info['file_name']
        blob=(source/filename).read_bytes()
        expected=hashes[info['sample']][mod]['png_sha256']
        if hashlib.sha256(blob).hexdigest()!=expected:
            raise ValueError(f'Bad original bytes {filename}')
        bgr=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
        h,w=bgr.shape[:2]
        assert [h,w]==[info['height'],info['width']]
        r=min(640/h,640/w)
        bgr=cv2.resize(bgr,(round(w*r),round(h*r)),interpolation=cv2.INTER_LINEAR)
        ok,encoded=cv2.imencode('.png',bgr,[cv2.IMWRITE_PNG_COMPRESSION,2])
        assert ok
        dest=cache/filename
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(encoded.tobytes())
        return filename,hashlib.sha256(encoded).hexdigest()
    with ThreadPoolExecutor(max_workers=5) as pool:
        outputs=dict(pool.map(process,members))
    (cache/'cache.json').write_text(json.dumps({'opencv':cv2.__version__,'inputs':len(outputs),
        'interpolation':'cv2.INTER_LINEAR at original RGBS2K aspect ratio, long edge 640; lossless PNG',
        'resize_before_degradation':True,'sha256':outputs},ensure_ascii=False),encoding='utf-8')
    if archive is not None:
        tmp=archive.with_suffix('.tmp')
        with tarfile.open(tmp,'w') as tar:
            tar.add(cache,arcname='images')
            for filename in ['freeze.json','input-hashes.json','camera-train.json','camera-val.json','sonar-train.json','sonar-val.json']:
                tar.add(data/filename,arcname='data/'+filename)
        os.replace(tmp,archive)
    print('cached',len(outputs),'images from frozen PNGs',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('data','source','cache','archive'):
        ap.add_argument('--'+name,type=Path,required=name!='archive')
    a=ap.parse_args()
    build(a.data,a.source,a.cache,a.archive)
