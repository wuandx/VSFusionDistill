"""Train/Val-only local migration audit, before queue launch."""
import os, sys, json, hashlib
from pathlib import Path
root=Path(os.environ['UXO_A_ROOT'])
sys.path.insert(0,str(root/'tools/baselines'))
import run_uxo_sonar_regime_aux_kd as A
import torch
out=A.OUT
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((out/'deployment-manifest.json').read_text())
checked=0
for name,entry in manifest.items():
    if name.startswith(('DataSet/','runs/uxo-sonar-regime-shift/tcam/','runs/recording-repartition-5890/assets/')):
        assert 'test' not in Path(name).name.lower(),name
        p=root/name
        assert p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],name
        checked+=1
base=out/'a0-seed8'
st=torch.load(base/'last_full.pth',map_location='cpu',weights_only=True)
raw=torch.load(base/'raw_epoch_9050steps.pth',map_location='cpu',weights_only=True)
assert st['epoch']==50 and st['step']==9050 and st['arm']=='A0' and st['seed']==8
assert st['optimizer']['state'] and len(st['history'])==50
assert st['cache_sha256']==sha(out/'teacher-roi-cache.pt')
assert A.tensor_sha(st['model'])==A.tensor_sha(raw['state_dict']) and raw['updates']==9050
assert all(torch.isfinite(v).all() for v in st['model'].values())
assert sha(base/'last_full.pth')=='881065e4af6ca0f0c3e0aceed0d20d6348cf1bb8aefd2e2fcab9a7621887113a'
assert sha(base/'raw_epoch_9050steps.pth')=='7928aac72b730aab960949e0156e9554cf7918f85449cd1b9b7dd773ca18d59f'
report={'checked_input_files':checked,'epoch':50,'step':9050,'optimizer_present':True,
 'raw_equals_full_model':True,'rng_present':'rng' in st,'resume_decision':'terminal evaluation only; no SGD replay required',
 'training_device':'NVIDIA GeForce RTX 5090 D v2','evaluation_device':torch.cuda.get_device_name(),
 'last_full_sha256':sha(base/'last_full.pth'),'raw_sha256':sha(base/'raw_epoch_9050steps.pth'),
 'failure_stage':'Val DataLoader pin-memory thread; CUDA OOM after raw export','test_content_read':False}
A.write(base/'recovery-origin.json',report)
A.write(out/'local-migration-audit.json',report)
print(json.dumps(report,indent=2))
