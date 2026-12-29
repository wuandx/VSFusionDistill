"""Windows-side RGBS50 queue recovery. Only manages the named WSL user unit."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = BASE.parents[1]/"runs"/"rgbs50-c2kd"
UNIT = "rgbs50-c2kd.service"
PY = "/home/ty/mycode/VSFusionDistill/.venv-gpu/bin/python"
LINK = "RGBS50-queue-guard.lnk"
LIMITS = [30, 60, 120, 240, 480]
STATE = OUT/"guard.json"

def read(p, default=None):
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))

def save(data):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(data,pid=os.getpid(),observed_at=time.time()),indent=2),encoding="utf-8")
    tmp.replace(STATE)

def event(msg):
    with (OUT/"guard.log").open("a",encoding="utf-8") as f:
        print(datetime.now().isoformat(timespec='seconds'),msg,file=f)

def wsl(*args,root=False):
    cmd=["wsl.exe","-d","Ubuntu-22.04"]+(["-u","root"] if root else [])+["-e",*args]
    return subprocess.run(cmd,cwd=BASE,timeout=30,capture_output=True,encoding="utf-8",
                          errors="replace",creationflags=subprocess.CREATE_NO_WINDOW)

def headroom():
    class Performance(ct.Structure):
        _fields_=[("cb",ct.c_ulong)]+[(k,ct.c_size_t) for k in
            "used limit peak physical available cache kernel paged nonpaged page".split()]+[
            (k,ct.c_ulong) for k in "handles processes threads".split()]
    p=Performance()
    if not ct.windll.psapi.GetPerformanceInfo(ct.byref(p),ct.sizeof(p)):
        raise ct.WinError()
    return (p.limit-p.used)*p.page//2**20

def retryable(q):
    if q.get("status")=="running":
        return True
    if q.get("status")!="failed":
        return False
    err=q.get("error","").lower().rstrip().splitlines()
    return any(k in line for line in err[-8:] for k in (
        "cuda error: unknown error","cuda out of memory","cuda error: out of memory",
        "cuda driver initialization failed","cuda-capable device is busy","cuda is not available",
        "cuda error: initialization error","no cuda gpus are available","cuda error: devices unavailable",
        "memoryerror","cannot allocate memory","can't allocate memory","dataloader worker (pid",
        "cudnn_status_alloc_failed","cublas_status_alloc_failed","cuda driver error: driver shutting down"))

def action(q,unit,free,attempts):
    if q.get("status")=="completed":
        return "completed"
    if unit in ("active","activating","deactivating","reloading"):
        return "monitor"
    if unit not in ("inactive","failed"):
        return "unknown"
    if not retryable(q):
        return "needs_review"
    if attempts>=len(LIMITS):
        return "retry_limit"
    return "low_memory" if free<4096 else "restart"

def launch():
    return wsl("systemd-run","--user","--unit="+UNIT,"--collect","--same-dir",
               "--property=MemoryHigh=5G","--setenv=OMP_NUM_THREADS=2",
               "--setenv=OPENBLAS_NUM_THREADS=1","--setenv=MKL_NUM_THREADS=2",
               "--setenv=RGBS50_WORKER_CAP=2","--setenv=MALLOC_ARENA_MAX=2",
               PY,"-B","-u","-m","rgbs50.run","--train")

def tick(s):
    q=read(OUT/"queue.json")
    if not q:
        raise RuntimeError("queue not readable")
    if (OUT/"guard.pause").exists():
        return "paused"
    if q["status"]=="completed":
        return "completed"
    now=time.time()
    free=headroom()
    unit=wsl("systemctl","--user","is-active",UNIT)
    active=unit.stdout.strip()
    hold=free < (4096 if s.get("memory_hold") else 2048)
    s.update(unit=active,free_commit_mib=free,job=q.get("current"),memory_hold=hold)
    if active=="active" and free<6144 and now-s.get("reclaim",0)>90:
        s["reclaim"]=now
        # Reclaim only clean/reclaimable file pages charged to this training service.
        r=wsl("sh","-c","echo '512M swappiness=0' > /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/rgbs50-c2kd.service/memory.reclaim",root=True)
        event(f"reclaim rc={r.returncode}, commit free {free} MiB")
    # Count checkpoint progress across all arms, including when startup rechecks old exports.
    progress=sum(len(read(p,[])) for p in OUT.glob("*/history.json"))
    if progress>s.get("epochs",-1):
        s.update(epochs=progress,attempts=0,next_try=0)
    attempts=s.get("attempts",0)
    mode=action(q,active,free,attempts)
    if mode=="monitor" and hold:
        return "memory_hold"
    if mode!="restart":
        if mode=="monitor":
            s.pop("down_since",None)
        return mode
    if now < max(s.setdefault("down_since",now)+20,s.get("next_try",0)):
        return "backoff"
    if q["status"]=="failed":
        (OUT/f"failure-{time.time_ns()}.json").write_text(json.dumps(q,indent=2),encoding="utf-8")
    if (OUT/"guard.pause").exists():
        return "paused"
    s.update(attempts=attempts+1,next_try=now+LIMITS[attempts])
    result=launch()
    event(f"launch {q.get('current')} attempt {attempts+1} rc={result.returncode} {result.stderr.strip()}")
    return "starting" if result.returncode==0 else "launch_error"

def main():
    import msvcrt
    lock=(OUT/"guard.lock").open("a+b")
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        return
    s=read(STATE,{})
    event(f"guard started pid={os.getpid()}")
    while True:
        try:
            mode=tick(s)
            if s.get("mode")!=mode:
                event(f"{mode} {s.get('job')} free={s.get('free_commit_mib')} MiB")
            s["mode"]=mode
            save(s)
            if mode=="completed":
                link=Path(os.environ["APPDATA"])/"Microsoft/Windows/Start Menu/Programs/Startup"/LINK
                link.unlink(missing_ok=True)
                return
        except Exception as exc:
            try:
                event(repr(exc))
            except OSError:
                pass
        time.sleep(15)

if __name__=="__main__":
    main()
