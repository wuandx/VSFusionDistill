"""Follow this one six-arm run through remote acceptance and local COCO verification."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def run(action, scoring=False):
    python = ["uv","run","--isolated","--with","pycocotools==2.0.11","python"] if scoring else [sys.executable]
    proc = subprocess.run([*python,"-B","run.py",action], cwd=HERE, capture_output=True, timeout=1800)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode("utf-8",errors="replace")[-1800:])
    return proc.stdout.decode("utf-8",errors="replace")


def log(message):
    print(datetime.now().astimezone().isoformat(timespec="seconds"),message,flush=True)


def main():
    previous = None
    collected = 0
    while True:
        try:
            state = json.loads(run("status"))
            if state.get("failures"):
                raise SystemExit(f"Remote endpoint needs inspection: {state['failures']}")
            count = len(state["complete"])
            if count > collected:
                log(run("collect",scoring=True).strip())
                collected = count
            if count == 6:
                result = json.loads((HERE/"results.json").read_bytes())
                assert len(result["arms"]) == 6 and len(result["pairs"]) == 5
                log("All six endpoints independently verified; five-pair report complete.")
                return
            mark = {n: p["complete_epochs"]//25 for n,p in state.get("progress",{}).items()}
            if mark != previous:
                log(f"Accepted {count}/6; completed 25-epoch intervals {mark}")
                previous = mark
            if time.time()-state["unix"] > 180:
                log("Checking stale queue and resubmitting if stopped")
                run("start")
        except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as error:
            log(f"Poll or collection will retry: {error}")
        time.sleep(45)


if __name__ == "__main__":
    main()
