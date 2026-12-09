"""Exercise the verifier on historical weights while the registered endpoints train."""
from pathlib import Path
from common import ROOT,SOURCE,CORE_SHA,read,sha,save
import verify_loss as verify
camera=SOURCE/'camera-teacher/train'
meta={ROOT/'camera/complete.json': dict(weights=str(camera/'raw_epoch_50.pth'),config=str(camera/'resolved_config.py'),
        raw_sha256=read(camera/'status.json')['raw_sha256']),
      ROOT/'finetune/complete.json': dict(weights=str(ROOT/'core.pth'),config=str(SOURCE/'seed-0/a/train/resolved_config.py'),
        raw_sha256=CORE_SHA)}
verify.read=lambda path: meta[path] if path in meta else read(path)
verify.save=lambda path,data: save(ROOT/'verifier-rehearsal.json',dict(historical_weights=True,**data))
verify.main()
