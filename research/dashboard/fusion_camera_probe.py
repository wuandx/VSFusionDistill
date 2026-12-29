"""Expose verified epoch summaries for the remote Bcam-deg-regime run."""
import json
import os
import re
import sys
from pathlib import Path

os.environ["PATH"] = "/usr/lib/wsl/lib:" + os.environ["PATH"]
sys.path.insert(0, "/root/wzl/recording-repartition-5890/dashboard")
from monitor import gpu_probe

base = Path(sys.argv[1])
raw = dict(run_path=str(base), results=[])
log = base.parent / "camera.log"
logs = log.read_text(errors="replace") if log.exists() else ""
sweep_log = base.parent / "camera-sweep.log"
sweep_lines = sweep_log.read_text(errors="replace").splitlines()[-12:] if sweep_log.exists() else []
rows = [
    dict(epoch=int(epoch), iter=int(step), loss=float(loss), lr=float(lr))
    for epoch, step, loss, lr in re.findall(
        r"\[camera/s\] ep (\d+) \| step (\d+)/9050 \| loss=([\d.]+) \| lr=([\d.]+)",
        logs,
    )
]
active = False
for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
    try:
        args = cmdline.read_bytes().split(b"\0")
        active |= b"tools/baselines/run_uxo_sonar_regime_fusion_lite.py" in args
    except OSError:
        continue

status_path = base / "status.json"
status = json.loads(status_path.read_text()) if status_path.exists() else {}
complete = status.get("updates") == 9050 and (base / "raw_epoch_9050steps.pth").is_file()
status.update(
    status="completed" if complete else "training" if active else "failed" if "Traceback" in logs else "stopped",
    epochs=50, total_updates=9050, steps_per_epoch=181, batch=8, seed=0,
    counts={"train": 1445, "val": 1531},
    completed_epochs=50 if complete else None,
    validation_cadence="每轮验证 Val1531 d0（batch 16，workers=0，pin_memory=False）",
)
results = {}
for epoch, mean_ap, ap50, ap75 in re.findall(
    r"\[camera/s\] ep (\d+) [^\n]*?Val1531 d0 mAP=([\d.]+)% AP50=([\d.]+)% AP75=([\d.]+)%",
    logs,
):
    results[int(epoch)] = dict(
        epoch=int(epoch), split="val", kind="actual_raw", final=False,
        path="训练日志 · Val1531 d0（百分数保留两位）",
        metrics={"pooled": {k: float(v) / 100 for k, v in
                            zip(("mAP", "AP50", "AP75"), (mean_ap, ap50, ap75))}},
    )
for step, metrics in status.get("val_history", {}).items():
    epoch = int(step) // 181
    results[epoch] = dict(epoch=epoch, split="val", kind="actual_raw",
                          final=complete and int(step)==9050, path="status.json · Val1531 d0",
                          metrics={"pooled": metrics["d0"]})
raw.update(
    status=status, rows=rows, last=rows[-1] if rows else None, record_count=len(rows),
    results=[results[epoch] for epoch in sorted(results)],
    raw_export_present=complete, final_checkpoint_present=(base / "last_full.pth").is_file(),
    gpu=gpu_probe(), logs=logs.splitlines()[-20:] + (["Val1531 十档相机验证"] + sweep_lines if sweep_lines else []),
    config_text=("model = dict(type='YOLOX-S', camera_head=dict(type='YOLOXHead'))\n"
                 "val_dataloader = dict(batch_size=16, num_workers=0, pin_memory=False)"),
)
def collect_pilot(pilot_log, seed=None):
    if not pilot_log.exists():
        return {}
    pilot_text = pilot_log.read_text(errors="replace")
    phases = re.findall(r"^PHASE training (\S+)", pilot_text, re.MULTILINE)
    finished = re.findall(r"^PHASE completed (\S+)", pilot_text, re.MULTILINE)
    current = phases[-1] if phases and phases[-1] not in finished else None
    section = pilot_text.rsplit(f"PHASE training {current}", 1)[-1] if current else ""
    epochs = re.findall(r"\[DA-CMOLD-Lite s\d+\] ep (\d+)/20 \| cls=([\d.]+) dqe=([\d.]+) beta=([\d.]+)", section)
    last = {}
    first = re.search(r"^FIRST UPDATE loss=([\d.]+)", section, re.MULTILINE)
    if first:
        last = dict(epoch=1, iter=1, loss=float(first[1]))
    if epochs:
        epoch, loss_cls, loss_dqe, beta = epochs[-1]
        last = dict(epoch=int(epoch), iter=int(epoch)*181, loss_cls=float(loss_cls),
                    loss_dqe=float(loss_dqe), beta=float(beta))
    running = False
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().rstrip(b"\0").split(b"\0")
            suffix = [] if seed is None else [b"--seed", str(seed).encode()]
            running |= args[3:] == [b"tools/baselines/queue_uxo_regime_fusion_pilot.py", *suffix]
        except OSError:
            continue
    validation_levels = re.findall(r"^\s*\[val1531 (\w+)\s*\] mAP=", section, re.MULTILINE)
    validation = None
    if last.get("epoch") == 20:
        validation = {"done": len(set(validation_levels)), "total": 10}
    return dict(current=current, finished=finished, running=running, last=last,
                               validation=validation, logs=pilot_text.splitlines()[-20:], gpu=raw["gpu"])
raw["fusion_pilot"] = collect_pilot(base.parent / "fusion-pilot.log")
raw["fusion_pilot"]["lanes"] = {str(seed): collect_pilot(base.parent / f"fusion-pilot-seed{seed}.log", seed) for seed in (1, 2)}

def collect_8seed_lane(lane_log, seeds_arg):
    if not lane_log.exists():
        return {}
    text = lane_log.read_text(errors="replace")
    phases = re.findall(r"^PHASE training (\S+)", text, re.MULTILINE)
    finished = re.findall(r"^PHASE completed (\S+)", text, re.MULTILINE)
    current = phases[-1] if phases and phases[-1] not in finished else None
    section = text.rsplit(f"PHASE training {current}", 1)[-1] if current else ""
    epochs = re.findall(r"\[DA-CMOLD-Lite s\d+\] ep (\d+)/20 \| cls=([\d.]+) dqe=([\d.]+) beta=([\d.]+)", section)
    last = {}
    first = re.search(r"^FIRST UPDATE loss=([\d.]+)", section, re.MULTILINE)
    if first:
        last = dict(epoch=1, iter=1, loss=float(first[1]))
    if epochs:
        epoch, loss_cls, loss_dqe, beta = epochs[-1]
        last = dict(epoch=int(epoch), iter=int(epoch)*181, loss_cls=float(loss_cls),
                    loss_dqe=float(loss_dqe), beta=float(beta))
    running = False
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().rstrip(b"\0").split(b"\0")
            running |= (b"tools/baselines/queue_uxo_regime_fusion_8seed.py" in args
                        and seeds_arg.encode() in args)
        except OSError:
            continue
    validation_levels = re.findall(r"^\s*\[val1531 (\w+)\s*\] mAP=", section, re.MULTILINE)
    validation = {"done": len(set(validation_levels)), "total": 10} if last.get("epoch") == 20 else None
    return dict(current=current, finished=finished, running=running, last=last,
                validation=validation, logs=text.splitlines()[-20:], gpu=raw["gpu"],
                log_path=lane_log.name)

lanes_8seed = {}
for lane_idx, seeds_pair in enumerate(("0,1", "2,3", "4,5", "6,7")):
    info = collect_8seed_lane(base.parent / f"fusion-8seed-b8-lane{lane_idx}.log", seeds_pair)
    for s in seeds_pair.split(","):
        lanes_8seed[s] = info
raw["fusion_8seed"] = {"lanes": lanes_8seed}

def collect_wave_lane(log_path, script_hint, jobs):
    if not log_path.exists():
        return {}
    text = log_path.read_text(errors="replace")
    phases = re.findall(r"^PHASE training (\S+)", text, re.MULTILINE)
    finished = re.findall(r"^PHASE completed (\S+)", text, re.MULTILINE)
    current = phases[-1] if phases and phases[-1] not in finished else None
    section = text.rsplit(f"PHASE training {current}", 1)[-1] if current else ""
    epochs = re.findall(
        r"\[(?:orig/s|sonar/s|zs/s|Gated-ReLU-SCAM s\d+|(?:self-kd|dablog-kd)/s\d+|(?:b0-622(?:-sonaraug)?)/s\d+|(?:b-obj-only|c-cls-mean|e-cls-shuf)/s\d+)\] ep (\d+)(?:/\d+)? \| (?:step (\d+)/\d+ \| )?(?:loss|det)=([\d.]+)"
        r"(?:[^\n]*?\bdet=([\d.]+))?(?:[^\n]*?\bkd_obj=([\d.]+))?(?:[^\n]*?\bkd_cls=([\d.]+))?(?:[^\n]*?\bkd_feat=([\d.]+))?(?:[^\n]*?\blr=([\d.]+))?",
        section,
    )
    rows = []
    for ep, step, loss, det_l, kd_obj_l, kd_cls_l, kd_feat_l, lr_v in epochs:
        row = dict(epoch=int(ep), iter=int(step) if step else int(ep) * 181, loss=float(loss))
        if det_l:
            row["loss_det"] = float(det_l)
        if kd_obj_l:
            row["kd/loss_obj"] = float(kd_obj_l)
        if kd_cls_l:
            row["kd/loss_cls"] = float(kd_cls_l)
        if kd_feat_l:
            row["kd/loss_feat"] = float(kd_feat_l)
        if lr_v:
            row["lr"] = float(lr_v)
        rows.append(row)
    last = rows[-1] if rows else {}
    val_rows = []
    for ep_s, val_tag, m_ap, ap50, ap75 in re.findall(
        r"ep (\d+)[^\n]*?Val(1531|885)(?: d0)? mAP=([\d.]+)% AP50=([\d.]+)% AP75=([\d.]+)%",
        section,
    ):
        ep_i = int(ep_s)
        val_rows.append(dict(
            epoch=ep_i, split="val", kind="actual_raw", final=(ep_i == 50),
            path=f"{log_path.name} · Val{val_tag} d0",
            metrics={"pooled": {"mAP": float(m_ap) / 100.0, "AP50": float(ap50) / 100.0, "AP75": float(ap75) / 100.0}},
        ))
    running = False
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().rstrip(b"\0").split(b"\0")
            running |= any(script_hint.encode() in a for a in args) and any(jobs.encode() in a for a in args)
        except OSError:
            continue
    return dict(current=current, finished=finished, running=running, last=last, rows=rows,
                results=val_rows, logs=text.splitlines()[-20:], gpu=raw["gpu"], log_path=str(log_path.name))

def collect_lite_lane(lane_log, script_hint, seed_val):
    if not lane_log.exists():
        return {}
    text = lane_log.read_text(errors="replace")
    phases = re.findall(r"^PHASE training (\S+)", text, re.MULTILINE)
    finished = re.findall(r"^PHASE completed (\S+)", text, re.MULTILINE)
    current = phases[-1] if phases and phases[-1] not in finished else None
    section = text.rsplit(f"PHASE training {current}", 1)[-1] if current else ""
    epochs = re.findall(
        r"\[DA-CMOLD-Lite s\d+\] ep (\d+)/20 \| cls=([\d.]+) dqe=([\d.]+) beta=([\d.]+)(?: \| lr=([\d.]+))?",
        section,
    )
    rows = []
    for ep, loss_cls, loss_dqe, beta, lr_v in epochs:
        row = dict(
            epoch=int(ep),
            iter=int(ep) * 181,
            loss=float(loss_cls) + 0.5 * float(loss_dqe),
            loss_cls=float(loss_cls),
            loss_dqe=float(loss_dqe),
            beta=float(beta),
        )
        if lr_v:
            row["lr"] = float(lr_v)
        rows.append(row)
    last = rows[-1] if rows else {}
    if not last:
        first = re.search(r"^FIRST UPDATE loss=([\d.]+)", section, re.MULTILINE)
        if first:
            last = dict(epoch=1, iter=1, loss=float(first[1]))
    running = False
    seed_b = str(seed_val).encode()
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().rstrip(b"\0").split(b"\0")
            has_script = any(script_hint.encode() in a for a in args)
            has_seed = any(
                args[i] == b"--seeds" and i + 1 < len(args) and args[i + 1] == seed_b
                for i in range(len(args))
            )
            running |= (has_script and has_seed)
        except OSError:
            continue
    val_matches = re.findall(
        r"^\s*\[val1531 (\w+)\s*\] mAP=\s*([\d.]+)% AP50=\s*([\d.]+)% AP75=\s*([\d.]+)%",
        section,
        re.MULTILINE,
    )
    val_rows = []
    for lv, m_ap, ap50, ap75 in val_matches:
        if lv == "d0":
            val_rows.append(dict(
                epoch=20, split="val", kind="actual_raw", final=True,
                path=f"{lane_log.name} · Val1531 d0",
                metrics={"pooled": {"mAP": float(m_ap) / 100.0, "AP50": float(ap50) / 100.0, "AP75": float(ap75) / 100.0}},
            ))
    validation = {"done": len({lv for lv, *_ in val_matches}), "total": 10} if last.get("epoch") == 20 else None
    return dict(current=current, finished=finished, running=running, last=last, rows=rows,
                results=val_rows, validation=validation, logs=text.splitlines()[-20:], gpu=raw["gpu"],
                log_path=str(lane_log.name))

def collect_sf_lite_lane(lane_log, script_hint, job_hint):
    if not lane_log.exists():
        return {}
    text = lane_log.read_text(errors="replace")
    phases = re.findall(r"^PHASE training (\S+)", text, re.MULTILINE)
    finished = re.findall(r"^PHASE completed (\S+)", text, re.MULTILINE)
    current = phases[-1] if phases and phases[-1] not in finished else None
    section = text.rsplit(f"PHASE training {current}", 1)[-1] if current else ""
    epochs = re.findall(
        r"\[SF-DQE-Lite s\d+\] ep (\d+)/20 \| step (\d+)/3620 \| cls=([\d.]+) dqe=([\d.]+) beta=([\d.]+) \| lr=([\d.]+)",
        section,
    )
    rows = []
    for ep, step, cls_l, dqe_l, beta_v, lr_v in epochs:
        rows.append(dict(
            epoch=int(ep), iter=int(step),
            loss=float(cls_l) + 0.5 * float(dqe_l),
            loss_cls=float(cls_l), loss_dqe=float(dqe_l),
            beta=float(beta_v), lr=float(lr_v),
        ))
    last = rows[-1] if rows else {}
    if not last:
        first = re.search(r"^FIRST UPDATE loss=([\d.]+)", section, re.MULTILINE)
        if first:
            last = dict(epoch=1, iter=1, loss=float(first[1]))
    running = False
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().rstrip(b"\0").split(b"\0")
            has_script = any(script_hint.encode() in a for a in args)
            has_job = any(
                args[i] == b"--jobs" and i + 1 < len(args) and job_hint.encode() in args[i + 1]
                for i in range(len(args))
            )
            running |= (has_script and has_job)
        except OSError:
            continue
    val_matches = re.findall(
        r"^\s*\[val1531 (\w+)\s*\] mAP=\s*([\d.]+)% AP50=\s*([\d.]+)% AP75=\s*([\d.]+)%",
        section,
        re.MULTILINE,
    )
    val_rows = []
    for lv, m_ap, ap50, ap75 in val_matches:
        if lv == "d0":
            val_rows.append(dict(
                epoch=20, split="val", kind="actual_raw", final=True,
                path=f"{lane_log.name} · Val1531 d0",
                metrics={"pooled": {"mAP": float(m_ap) / 100.0, "AP50": float(ap50) / 100.0, "AP75": float(ap75) / 100.0}},
            ))
    validation = {"done": len({lv for lv, *_ in val_matches}), "total": 10} if last.get("epoch") == 20 else None
    return dict(current=current, finished=finished, running=running, last=last, rows=rows,
                results=val_rows, validation=validation, logs=text.splitlines()[-20:], gpu=raw["gpu"],
                log_path=str(lane_log.name))

raw["wave_runs"] = {
    "wave9-lane-b": collect_wave_lane(base.parent / "wave9-kd-controls/wave9-lane-b.log", "run_uxo_wave9_kd_controls.py", "b-obj-only:0"),
    "wave9-lane-c": collect_wave_lane(base.parent / "wave9-kd-controls/wave9-lane-c.log", "run_uxo_wave9_kd_controls.py", "c-cls-mean:0"),
    "wave9-lane-e": collect_wave_lane(base.parent / "wave9-kd-controls/wave9-lane-e.log", "run_uxo_wave9_kd_controls.py", "e-cls-shuf:0"),
    **{
        f"wave7-generic-aug-lite-s{s}": collect_lite_lane(
            base.parent / f"wave7-generic-aug-lite/lane-seed{s}.log",
            "run_uxo_wave7_generic_aug_lite.py",
            s,
        )
        for s in range(3)
    },
    "wave8-lane1": collect_sf_lite_lane(base.parent / "wave8-sf-dqe-pilot/wave8-lane1.log", "run_uxo_wave8_sf_dqe_pilot.py", "w8-b0-sfdqe-nogconf:0"),
    "wave8-lane2": collect_sf_lite_lane(base.parent / "wave8-sf-dqe-pilot/wave8-lane2.log", "run_uxo_wave8_sf_dqe_pilot.py", "w8-sonaraug-sfdqe:0"),
    "wave8-lane3": collect_sf_lite_lane(base.parent / "wave8-sf-dqe-pilot/wave8-lane3.log", "run_uxo_wave8_sf_dqe_pilot.py", "w8-b0-sfdqe:0"),
    "w1-7": collect_wave_lane(base.parent / "wave1/w1-7-lane.log", "run_uxo_wave1_ablations.py", "w1-7-c1-orig-w1:0"),
    "b0-sonaraug": collect_wave_lane(base.parent / "wave2/b0-sonaraug.log", "run_uxo_wave2_sonaraug.py", "b0-sonaraug:0"),
    "b0-sonaraug-lane34": collect_wave_lane(base.parent / "wave2/b0-sonaraug-lane34.log", "run_uxo_wave2_sonaraug.py", "b0-sonaraug:3,b0-sonaraug:4"),
    "b0-sonaraug-lane56": collect_wave_lane(base.parent / "wave2/b0-sonaraug-lane56.log", "run_uxo_wave2_sonaraug.py", "b0-sonaraug:5,b0-sonaraug:6"),
    "b0-sonaraug-lane7": collect_wave_lane(base.parent / "wave2/b0-sonaraug-lane7.log", "run_uxo_wave2_sonaraug.py", "b0-sonaraug:7"),
    "c1-zs-sonaraug": collect_wave_lane(base.parent / "wave2/c1-zs-sonaraug.log", "run_uxo_wave2_sonaraug.py", "c1-zs-sonaraug:0"),
    **{
        f"wave2-sonaraug-lite-s{s}": collect_lite_lane(
            base.parent / f"wave2-sonaraug-lite/lane-seed{s}.log",
            "run_uxo_wave2_sonaraug_lite.py",
            s,
        )
        for s in range(8)
    },
    "wave2b-s0": collect_wave_lane(base.parent / "wave2b-sonaraug-lite/lane-seed0.log", "queue_uxo_wave2b_sonaraug_lite.py", "--seeds 0"),
    "wave2b-s1": collect_wave_lane(base.parent / "wave2b-sonaraug-lite/lane-seed1.log", "queue_uxo_wave2b_sonaraug_lite.py", "--seeds 1"),
    "wave2b-s2": collect_wave_lane(base.parent / "wave2b-sonaraug-lite/lane-seed2.log", "queue_uxo_wave2b_sonaraug_lite.py", "--seeds 2"),
    "wave2d-zs": collect_wave_lane(base.parent / "wave2/wave2d-zs.log", "run_uxo_wave2_sonaraug.py", "c1-zs-sonaraug:3"),
    "wave2d-orig": collect_wave_lane(base.parent / "wave2/wave2d-orig.log", "run_uxo_wave2_sonaraug.py", "c1-orig-sonaraug:0"),
    "wave4-scam": collect_wave_lane(base.parent / "wave4/wave4-scam.log", "run_uxo_wave4_scam.py", "scam"),
    "wave5-self-kd": collect_wave_lane(base.parent / "wave5-spatial-kd/wave5-self-kd.log", "run_uxo_wave5_spatial_kd.py", "self-kd:0"),
    "wave5-dablog-kd": collect_wave_lane(base.parent / "wave5-spatial-kd/wave5-dablog-kd.log", "run_uxo_wave5_spatial_kd.py", "dablog-kd:0"),
    "wave7-lane1": collect_wave_lane(base.parent / "wave7-sonaraug-audit/wave7-lane1.log", "run_uxo_wave7_sonaraug_audit.py", "only-fog:0"),
    "wave7-lane2": collect_wave_lane(base.parent / "wave7-sonaraug-audit/wave7-lane2.log", "run_uxo_wave7_sonaraug_audit.py", "only-stripe:0"),
    "wave7-lane3": collect_wave_lane(base.parent / "wave7-sonaraug-audit/wave7-lane3.log", "run_uxo_wave7_sonaraug_audit.py", "generic-aug:0"),
}
if len(sys.argv) == 3 and sys.argv[2] == "sweep":
    sweep_text = sweep_log.read_text(errors="replace") if sweep_log.exists() else ""
    scores = re.findall(r"^(bcam-deg-regime|tcam) (\w+) (\{.*\})$", sweep_text, re.MULTILINE)
    reported = {}
    for branch, level, payload in scores:
        score = json.loads(payload)
        reported[branch, level] = (
            f"{branch} {level} | mAP {score['mAP']:.2%} | AP50 {score['AP50']:.2%}"
        )
    running = False
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            running |= b"tools/baselines/evaluate_uxo_regime_fusion_cameras.py" in cmdline.read_bytes().split(b"\0")
        except OSError:
            continue
    done = all((base.parent / "camera-sweep" / name / "metrics.json").is_file()
               for name in ("bcam-deg-regime", "tcam"))
    raw.update(
        run_path=str(base.parent / "camera-sweep"), results=[], rows=[], last=None,
        status={"status": "completed" if done else "training" if running else "failed" if "Traceback" in sweep_text else "stopped",
                "validation_cadence": f"已输出 {len(reported)}/20 个相机 × 退化档结果",
                "counts": {"val": 1531}},
        logs=list(reported.values()) + (sweep_text.splitlines()[-12:] if not done else []),
        log_path=str(sweep_log), config_text="", final_checkpoint_present=False,
        raw_export_present=False,
    )
print(json.dumps(raw))
