"""Stage-2 gate 2/3: is a seed reproducible, and what does determinism cost?

Runs the same training command twice with `UXO_DETERMINISTIC=1` and compares the final
weights bit for bit. The switch is `warn_only=True`, so a run survives an op that has no
deterministic implementation -- the weight comparison is the gate, the warning list only
explains a failure.

Each run is 2 epochs (362 steps) with the cosine schedule still spanning 9,050 steps, so
the learning-rate schedule matches a full run's opening.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
RUNNER = ROOT / "tools/baselines/run_uxo_sonar_regime_kd.py"
OUT = ROOT / "runs/uxo-sonar-regime-kd-stage2"
GATE = OUT / "_gate"
PY = "/home/ty/workspace/projects/VSFusionDistill/.venv-gpu/bin/python"

STOP_AFTER = 362
EPOCH_RE = re.compile(
    r"ep (\d+) \| step (\d+)/(\d+) \| loss=([\d.]+).*?kd_obj=([\d.]+) kd_cls=([\d.]+)"
    r".*?pairs=([\d.]+) act=([\d.]+).*?([\d.]+)s")
NONDET_RE = re.compile(r"does not have a deterministic implementation", re.I)


def state_sha(path: Path) -> str:
    sd = torch.load(str(path), map_location="cpu", weights_only=True)["state_dict"]
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_once(tag: str, form: str, kd_scale: float, deterministic: bool, seed: int) -> Dict[str, Any]:
    out_dir = GATE / tag
    if out_dir.exists():
        shutil.rmtree(out_dir)
    env = dict(os.environ)
    env["UXO_DETERMINISTIC"] = "1" if deterministic else "0"
    cmd = [PY, str(RUNNER), "train-kd", "--form", form, "--seed", str(seed),
           "--kd-scale", str(kd_scale), "--stop-after", str(STOP_AFTER),
           "--out-dir", str(out_dir)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    wall = time.time() - t0
    if proc.returncode != 0:
        return {"tag": tag, "ok": False, "returncode": proc.returncode,
                "stderr_tail": proc.stderr[-3000:]}

    epochs = [{"epoch": int(m[0]), "step": int(m[1]), "loss": float(m[3]),
               "kd_obj": float(m[4]), "kd_cls": float(m[5]),
               "pairs": float(m[6]), "act": float(m[7]), "seconds": float(m[8])}
              for m in EPOCH_RE.findall(proc.stdout + proc.stderr)]
    nondet_ops = sorted({ln.strip() for ln in (proc.stdout + proc.stderr).splitlines()
                         if NONDET_RE.search(ln)})
    raw = out_dir / f"raw_epoch_{STOP_AFTER}steps.pth"
    return {
        "tag": tag,
        "ok": True,
        "form": form,
        "kd_scale": kd_scale,
        "seed": seed,
        "deterministic": deterministic,
        "wall_seconds": wall,
        "epochs": epochs,
        "state_sha256": state_sha(raw) if raw.exists() else None,
        "nondeterministic_op_warnings": nondet_ops,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    GATE.mkdir(parents=True, exist_ok=True)

    plan = [
        ("det-orig-run1", "orig", 1.0, True),
        ("det-orig-run2", "orig", 1.0, True),
        ("det-zs-run1", "zs", 1.0, True),
        ("det-zs-run2", "zs", 1.0, True),
        ("nondet-orig-timing", "orig", 1.0, False),
    ]
    runs: List[Dict[str, Any]] = []
    for tag, form, scale, det in plan:
        r = run_once(tag, form, scale, det, args.seed)
        runs.append(r)
        if not r["ok"]:
            print(f"[{tag}] 失败 returncode={r['returncode']}", flush=True)
            print(r["stderr_tail"], flush=True)
            continue
        print(f"[{tag}] sha={r['state_sha256'][:16]}  "
              f"loss={[e['loss'] for e in r['epochs']]}  "
              f"epoch_seconds={[e['seconds'] for e in r['epochs']]}  "
              f"非确定算子告警 {len(r['nondeterministic_op_warnings'])} 条", flush=True)

    by = {r["tag"]: r for r in runs if r.get("ok")}
    verdicts: Dict[str, Any] = {}
    for form in ("orig", "zs"):
        a, b = by.get(f"det-{form}-run1"), by.get(f"det-{form}-run2")
        if not (a and b):
            verdicts[form] = {"comparable": False}
            continue
        verdicts[form] = {
            "comparable": True,
            "state_identical": a["state_sha256"] == b["state_sha256"],
            "loss_identical": [e["loss"] for e in a["epochs"]] == [e["loss"] for e in b["epochs"]],
            "sha_run1": a["state_sha256"],
            "sha_run2": b["state_sha256"],
            "loss_run1": [e["loss"] for e in a["epochs"]],
            "loss_run2": [e["loss"] for e in b["epochs"]],
            "nondeterministic_ops": sorted(set(a["nondeterministic_op_warnings"])
                                           | set(b["nondeterministic_op_warnings"])),
        }

    timing: Dict[str, Any] = {}
    nd, det = by.get("nondet-orig-timing"), by.get("det-orig-run1")
    if nd and det:
        nd_s = sum(e["seconds"] for e in nd["epochs"])
        det_s = sum(e["seconds"] for e in det["epochs"])
        timing = {"nondeterministic_epoch_seconds": [e["seconds"] for e in nd["epochs"]],
                  "deterministic_epoch_seconds": [e["seconds"] for e in det["epochs"]],
                  "ratio": det_s / nd_s if nd_s else None,
                  "gate3_threshold": 1.5,
                  "within_threshold": (det_s / nd_s) <= 1.5 if nd_s else None}

    report = {
        "date": time.strftime("%Y-%m-%d"),
        "seed": args.seed,
        "stop_after_steps": STOP_AFTER,
        "runs": runs,
        "verdicts": verdicts,
        "timing": timing,
    }
    (OUT / "determinism-gate.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    for form, v in verdicts.items():
        if not v.get("comparable"):
            print(f"{form}: 未取得可比结果")
            continue
        print(f"{form:5s} 权重逐位一致={v['state_identical']}  损失一致={v['loss_identical']}  "
              f"非确定算子 {len(v['nondeterministic_ops'])} 个")
    if timing.get("ratio"):
        print(f"\n确定性开销 {timing['ratio']:.3f}×  "
              f"（闸门 3 上限 1.5×，{'通过' if timing['within_threshold'] else '超限'}）")
    print(f"\n留证 {OUT / 'determinism-gate.json'}")


if __name__ == "__main__":
    main()
