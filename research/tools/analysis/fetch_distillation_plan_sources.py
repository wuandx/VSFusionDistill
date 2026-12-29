"""Fetch primary papers/fixed source snapshots for the dated design audit."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import urllib.request
import fitz

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'related_work/surveys/sonar-regime-plan-review-20261214/source'
URLS = {
 'dcd.pdf': 'https://openaccess.thecvf.com/content/CVPR2023/papers/Lee_Decomposed_Cross-Modal_Distillation_for_RGB-Based_Temporal_Action_Detection_CVPR_2023_paper.pdf',
 'crosskd.pdf': 'https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_CrossKD_Cross-Head_Knowledge_Distillation_for_Object_Detection_CVPR_2024_paper.pdf',
 'c2kd.pdf': 'https://openaccess.thecvf.com/content/CVPR2024/papers/Huo_C2KD_Bridging_the_Modality_Gap_for_Cross-Modal_Knowledge_Distillation_CVPR_2024_paper.pdf',
 'mfh.pdf': 'https://arxiv.org/pdf/2206.06487',
 'crkd.pdf': 'https://openaccess.thecvf.com/content/CVPR2024/papers/Zhao_CRKD_Enhanced_Camera-Radar_Object_Detection_with_Cross-modality_Knowledge_Distillation_CVPR_2024_paper.pdf',
 'lsmi.pdf': 'https://raw.githubusercontent.com/mlresearch/v267/main/assets/yang25aj/yang25aj.pdf',
 'harsanyi.pdf': 'https://proceedings.mlr.press/v202/chen23s/chen23s.pdf',
 'metadistil.pdf': 'https://aclanthology.org/2022.acl-long.485.pdf',
 'mldg.pdf': 'https://cdn.aaai.org/ojs/11596/11596-13-15124-1-2-20201228.pdf',
 'rctdistill.pdf': 'https://openaccess.thecvf.com/content/ICCV2025/papers/Bang_RCTDistill_Cross-Modal_Knowledge_Distillation_Framework_for_Radar-Camera_3D_Object_Detection_ICCV_2025_paper.pdf',
 'dkd.pdf': 'https://openaccess.thecvf.com/content/CVPR2022/papers/Zhao_Decoupled_Knowledge_Distillation_CVPR_2022_paper.pdf',
 'c2kd-helper.py': 'https://raw.githubusercontent.com/huofushuo/C2KD/f22bb52e2bc370bf4c871ae4d9245a5c50d351f4/ave/utils/helper.py',
 'crosskd-gfl.py': 'https://raw.githubusercontent.com/jbwang1997/CrossKD/87e156a46259e3a516b65fc6a049b200b9ab0d54/mmdet/models/detectors/crosskd_gfl.py',
 'mfh-overlap.py': 'https://raw.githubusercontent.com/zihuixue/MFH/e6e4e856e413c07faed72bc7e86bfdbdf84f9e1b/vggsound/modality_general/cal_overlap_permute.py',
 'crkd-distiller.py': 'https://raw.githubusercontent.com/Song-Jingyu/CRKD/c7e6893fd0083b70f90903d099c76cb3863564b1/mmdet3d/models/fusion_models/feature_response_distiller.py',
 'lsmi-main.py': 'https://raw.githubusercontent.com/GeWu-Lab/LSMI_Estimator/13e4db2e033a3721d5ea7c0e31c540b3445a5532/main_lsmi.py',
 'metadistil-loops.py': 'https://raw.githubusercontent.com/JetRunner/MetaDistil/80e60c11de531b10d1f06ceb2b71c70665bb6aff/cv/helper/meta_loops.py',
 'dkd-readme.md': 'https://raw.githubusercontent.com/megvii-research/mdistiller/master/README.md',
}

def fetch(item):
    name, url = item
    try:
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=35) as r:
            data = r.read()
        if name.endswith('.pdf') and not data.startswith(b'%PDF'):
            raise ValueError('response is not PDF')
        (OUT / name).write_bytes(data)
        if name.endswith('.pdf'):
            doc = fitz.open(stream=data, filetype='pdf')
            (OUT / (name + '.txt')).write_text('\n'.join(f'\n=== PDF page {i+1} ===\n'+p.get_text() for i,p in enumerate(doc)), encoding='utf-8')
        return {'name':name, 'url':url, 'status':'downloaded', 'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest()}
    except Exception as exc:
        return {'name':name, 'url':url, 'status':'failed', 'error':str(exc)}

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(fetch, URLS.items()))
    (OUT.parent / 'sources.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(rows, ensure_ascii=False, indent=2))
