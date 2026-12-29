"""Stage-2 serial queue for the 24 UXO sonar-regime KD runs.

Seed-major order, so the pre-registered 2.1 interim check can run as soon as seeds 0-2
are complete. One GPU, one arm at a time, all arms deterministic.

Idempotent: an arm whose status.json already reports 9,050 updates is skipped, so the
queue can be restarted after an interruption and a half-finished arm resumes from its own
last_full.pth. A stop list (queue-stop.txt, one arm directory name per line) is re-read
before every arm, which is how the 2.1 stop condition is applied without editing the plan.

A failed arm stops the queue: a systematic failure should not burn the remaining hours.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
PY = "/home/ty/workspace/projects/VSFusionDistill/.venv-gpu/bin/python"
RUNNER = ROOT / "tools/baselines/run_uxo_sonar_regime_kd.py"
STAGE2 = ROOT / "runs/uxo-sonar-regime-kd-stage2"
LOG_DIR = STAGE2 / "logs"
STATE_PATH = STAGE2 / "queue-state.json"
STOP_PATH = STAGE2 / "queue-stop.txt"
TOTAL_STEPS = 9050


def arms() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for seed in range(8):
        b0 = f"b0-sonar-seed{seed}"
        out.append({"name": b0, "seed": seed, "form": "none",
                    "argv": ["train-b0", "--seed", str(seed), "--out-dir", str(STAGE2 / b0)]})
        for form in ("orig", "zs"):
            name = f"c1-{form}-seed{seed}"
            out.append({"name": name, "seed": seed, "form": form,
                        "argv": ["train-kd", "--form", form, "--seed", str(seed),
                                 "--out-dir", str(STAGE2 / name)]})
    return out


def load_state() -> Dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"arms": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def save_state(state: Dict[str, Any]) -> None:
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE_PATH)


def is_done(arm: Dict[str, Any]) -> bool:
    status = STAGE2 / arm["name"] / "status.json"
    if not status.exists():
        return False
    try:
        return int(json.loads(status.read_text(encoding="utf-8"))["updates"]) == TOTAL_STEPS
    except (KeyError, ValueError, json.JSONDecodeError):
        return False


def verify_arm(arm: Dict[str, Any]) -> str:
    """Empty string when the arm is acceptable, otherwise the reason it is not."""
    status = STAGE2 / arm["name"] / "status.json"
    if not status.exists():
        return "no status.json"
    s = json.loads(status.read_text(encoding="utf-8"))
    if int(s.get("updates", -1)) != TOTAL_STEPS:
        return f"updates={s.get('updates')} != {TOTAL_STEPS}"
    if s.get("deterministic") is not True:
        return "deterministic flag is not true"
    return ""


def stop_list() -> List[str]:
    if not STOP_PATH.exists():
        return []
    return [ln.strip() for ln in STOP_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    plan = arms()
    env = dict(os.environ)
    env["UXO_DETERMINISTIC"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    for i, arm in enumerate(plan, start=1):
        name = arm["name"]
        entry = state["arms"].setdefault(name, {})
        if is_done(arm):
            entry.update(status="done", note="already complete")
            save_state(state)
            print(f"[queue] skip {name} ({i}/{len(plan)}) already complete", flush=True)
            continue
        if name in stop_list():
            entry.update(status="skipped", note="queue-stop.txt")
            save_state(state)
            print(f"[queue] skip {name} ({i}/{len(plan)}) on stop list", flush=True)
            continue

        entry.update(status="running", started=time.strftime("%Y-%m-%d %H:%M:%S"))
        save_state(state)
        print(f"[queue] start {name} ({i}/{len(plan)})", flush=True)
        t0 = time.time()
        with (LOG_DIR / f"{name}.log").open("a", encoding="utf-8") as log:
            proc = subprocess.run([PY, str(RUNNER), *arm["argv"]], env=env,
                                  stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
        elapsed = time.time() - t0
        entry.update(exit_code=proc.returncode, seconds=round(elapsed, 1),
                     finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        if proc.returncode != 0:
            entry.update(status="failed")
            save_state(state)
            print(f"[queue] FAILED {name} exit={proc.returncode} after {elapsed:.0f}s "
                  f"-> see {LOG_DIR / (name + '.log')}; queue stopped", flush=True)
            raise SystemExit(1)
        entry.update(status="done" if is_done(arm) else "incomplete")
        save_state(state)
        problem = verify_arm(arm)
        if problem:
            entry.update(status="failed", note=problem)
            save_state(state)
            print(f"[queue] FAILED {name}: {problem}; queue stopped", flush=True)
            raise SystemExit(1)
        print(f"[queue] done {name} in {elapsed / 60:.1f} min ({i}/{len(plan)})", flush=True)

        if arm["seed"] == 2 and arm["form"] == "zs":
            print("[queue] seeds 0-2 complete: 2.1 interim check can run", flush=True)

    print("[queue] all arms finished", flush=True)


if __name__ == "__main__":
    main()
