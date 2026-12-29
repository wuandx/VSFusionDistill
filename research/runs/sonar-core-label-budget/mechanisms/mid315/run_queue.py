"""Run each frozen Core315 pair on the released GPU, stopping at the first failed check."""
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from prepare import HERE, INPUTS, read, sha, frozen


def execute(seed, action, arm=None):
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log=HERE/"logs"/f"seed{seed}-{action}{'-'+arm if arm else ''}-{stamp}.log"
    cmd=[sys.executable,"-B","-u",str(HERE/"run315.py"),action,"--seed",str(seed)]
    if arm:
        cmd+=["--arm",arm]
    print(stamp,seed,action,arm or "",flush=True)
    with log.open("x") as output:
        subprocess.run(cmd,stdout=output,stderr=subprocess.STDOUT,check=True,cwd=HERE)


if __name__=="__main__":
    assert (INPUTS/"cpu-preflight.json").is_file()
    manifest=read(HERE/"manifest.json")
    assert manifest["budget"]==315 and len(manifest["runs"])==9
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    (HERE/"logs").mkdir(exist_ok=True)
    with (HERE/"logs/queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed in range(3):
            execute(seed,"core")
            for arm in ("a","c"):
                execute(seed,"probe",arm)
            execute(seed,"check-probe")
            for arm in ("a","c"):
                execute(seed,"student",arm)
            execute(seed,"verify")
        checks=[HERE/f"seed-{s}/budget-315/pair-verified.json" for s in range(3)]
        assert all(read(p)["passed"] for p in checks)
        frozen(HERE/"queue-complete.json",dict(pairs=[sha(p) for p in checks],seed_count=3,
               supervised_endpoints=3,second_stage_endpoints=6,test_content_read=False))
    print("Core315: 9 endpoints and all three pairs verified.",flush=True)
