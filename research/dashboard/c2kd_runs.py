"""Read the UXO C²KD queue and its completed, paired Val1531 endpoints."""
from functools import lru_cache
import json
import math
from statistics import mean
import subprocess
import time

SEEDS = (11, 23, 37)
ARMS = ("a0", "m1", "m3")
JOBS = {"teacher": 0, **{f"{arm}-s{seed}": seed for seed in SEEDS for arm in ARMS}}
LABELS = dict(m4="双代理头", teacher="光学教师", a0="纯声呐", m1="固定教师全类别 KD", m3="双向筛选与非目标类 KD")
EPOCHS = 50
BATCH = 8


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


@lru_cache(maxsize=1)
def wsl_service(time_bucket, service="uxo-c2kd-training.service"):
    try:
        result = subprocess.run(["wsl.exe", "-d", "Ubuntu-22.04", "-e", "systemctl", "--user",
                                 "is-active", service],
                                capture_output=True, timeout=2, check=False)
        return result.stdout.decode("ascii", errors="replace").strip()
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


@lru_cache(maxsize=1)
def gpu_sample(time_bucket):
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=2)
        for row in result.splitlines():
            name, util, used, total = (item.strip() for item in row.split(","))
            if "5060 Ti" in name:
                return dict(name=name, util=int(util), used_mib=int(used), total_mib=int(total))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def extract(root, name, freeze, queue, rgb=False):
    epochs = 20 if rgb else EPOCHS
    run = root / name
    teacher = name.startswith("teacher")
    arm = name.split("-", 1)[0].lower()
    seed = (0 if teacher else int(name.split("-s")[1])) if rgb else JOBS[name]
    train, val = ("optical-train", "optical-holdout") if teacher else ("train", "val")
    train_count = freeze["manifests"][train]["pairs"]
    val_count = freeze["manifests"][val]["pairs"]
    steps = math.ceil(train_count / BATCH)
    total = epochs * steps
    now = time.time()
    progress = read(run / "progress.json", {}) or {}
    history = read(run / "history.json", []) or []
    summary = read(run / "summary.json", {}) or {}
    signature = read(run / "config.json", {}) or {}
    phase = progress.get("phase")
    evaluated = summary.get("primary", {})
    completed = (summary.get("reloaded") and summary.get("updates") == total
                 and evaluated.get("frames") == val_count
                 and (run / ("optical.pt" if teacher else "sonar.pt")).is_file())
    results = []
    if completed:
        results.append(dict(epoch=epochs, final=True, path=f"{name}/{summary['evaluation']}/metrics.json",
                            metrics=dict(pooled=evaluated, per_class={
                                key: dict(mAP=value) for key, value in evaluated["per_class_mAP"].items()
                            })))
    stamp = progress.get("observed_at", queue.get("observed_at"))
    active = queue.get("active") == name
    queue_state = queue.get("state")
    if queue_state == "running" and now - max(queue.get("observed_at", 0), stamp or 0) > 75:
        service = wsl_service(int(now / 10), "rgbs50-c2kd.service") if rgb else wsl_service(int(now / 10))
        if service in ("inactive", "failed"):
            queue_state = "stopped"
    error = None
    if completed:
        state = "completed"
    elif active:
        state = {"failed": "failed", "stopped": "stopped"}.get(queue_state)
        if state is None:
            state = "training" if phase in ("training", "validating") else "starting"
            if stamp and now - stamp > 75:
                state = "stale"
        if state == "failed":
            error = f"WSL 训练退出码 {queue.get('exit_code')}，请查看本机运行日志。"
    else:
        state = "blocked" if queue_state in ("failed", "stopped") else "queued"
        error = "待同卡串行执行。" if state == "queued" else "等待本机队列恢复。"
    if phase == "validating" and state == "training":
        error = f"正在评测 {progress.get('val_frames', 0)} / {val_count} 帧"
    rows = [dict(iter=x["updates"], epoch=x["epoch"], loss=x["total"], lr=x["last_lr"],
                 time=x.get("seconds_per_step"), loss_det=x["det_s"],
                 **({"kd/loss_cls": x["weighted_kd"] + x.get("weighted_local", 0)} if arm in ("m1", "m3", "m4") else {}))
            for x in history]
    current = total if completed else progress.get("updates", 0)
    epoch = epochs if completed else progress.get("epoch", 0)
    last_row = rows[-1] if rows else {}
    last = dict(last_row, loss=progress.get("batch_loss", last_row.get("loss")))
    cfg = dict(model="YOLOX-S", modality="camera" if teacher else "sonar",
               train_images=train_count, val_images=val_count, seed=seed, epochs=epochs, batch=BATCH,
               train_recordings=14 if teacher else 17, val_recordings=3 if teacher else 19,
               input_summary="640 BGR · 右下补边", optimizer=dict(type="SGD", lr=.00125, momentum=.9,
                                                               weight_decay=.0005),
               precision="BF16 前向 · FP32 损失与评测", fresh_coco=True, distillation=arm in ("m1", "m3", "m4"),
               dataset_sha256=signature.get("train"), initialization_sha256=signature.get("initial"),
               clip_grad=dict(max_norm=35), validation_cadence=f"第 {epochs} 轮 · {val_count} 帧",
               test_cfg=dict(score_thr=.01, nms=dict(iou_threshold=.65), max_per_img=100))
    prefix, title = "uxo_c2kd_", "UXO"
    if rgb:
        scale = name.split("-")[1] if name.startswith(("teacher-","M4-M-","M4-L-")) else "S"
        prefix, title = "rgbs50_", f"RGBS50 · {scale} 教师"
        if teacher:
            cfg["model"] = "YOLOX-"+scale
        elif arm != "a0":
            cfg["teacher_model"] = "YOLOX-"+scale
        else:
            title="RGBS50"
        cfg.pop("train_recordings")
        cfg.pop("val_recordings")
        cfg.update(train_sequences=30, val_sequences=10)
        if state == "failed":
            error = "队列中断，请检查本机日志。"
    return dict(id=prefix+name.lower(), title=f"{title} C²KD · {LABELS[arm]} · seed {seed}",
                experiment_name=name, state=state, scope="current", host="本机 WSL · RTX 5060 Ti",
                connected=state in ("training", "starting"), observed_at=stamp,
                log_age=max(0, now-stamp) if stamp else None, error=error, configuration=cfg,
                progress=dict(current=current, total=total, epoch=epoch, epochs=epochs,
                              percent=100*current/total, steps_per_epoch=steps,
                              seconds_per_iter=last_row.get("time"),
                              eta_seconds=(total-current)*last_row["time"] if last_row.get("time") else None,
                              in_epoch=current - max(0, epoch-1)*steps, phase=phase,
                              val_frames=progress.get("val_frames"), val_total=val_count,
                              paired=progress.get("paired"), passed=progress.get("passed")),
                last=last, series=rows, record_count=len(rows),
                results=results, latest_val=results[-1] if results else None,
                timing=dict(started_at=signature and (run / "config.json").stat().st_mtime or None,
                            ended_at=stamp if completed else None),
                gpu=gpu_sample(int(now / 10)) if state == "training" else None,
                artifacts=dict(final_checkpoint=completed, raw_export=completed))


def load(root):
    directory = root / "runs/uxo-c2kd-sonar-regime"
    freeze = read(directory / "data/freeze.json")
    if not freeze:
        return [], None
    queue = read(directory / "queue.json", {}) or {}
    views = [extract(directory, name, freeze, queue) for name in JOBS]
    scores = {entry["experiment_name"]: entry["latest_val"]["metrics"]["pooled"]["mAP"]
              for entry in views if entry["latest_val"]}
    by_job = {entry["experiment_name"]: entry for entry in views}
    rows, deltas = [], []
    for seed in SEEDS:
        names = [f"{arm}-s{seed}" for arm in ARMS]
        a0, m1, m3 = (scores.get(name) for name in names)
        delta = (m3 - a0) if m3 is not None and a0 is not None else None
        if delta is not None:
            deltas.append(delta)
        rows.append(dict(seed=seed, scores=[a0, m1, m3],
                         states=[by_job[name]["state"] for name in names], delta=delta))
    complete = len(deltas) == len(SEEDS)
    return views, dict(rows=rows, completed=sum(name != "teacher" for name in scores),
                       teacher=by_job["teacher"]["state"], teacher_map=scores.get("teacher"),
                       mean_delta=mean(deltas) if complete else None,
                       positive=sum(x > 0 for x in deltas) if complete else None,
                       confirmed_gate=(mean(deltas) >= .01 and sum(x > 0 for x in deltas) >= 2)
                       if complete else None)

def load_rgb(root):
    directory = root / "runs/rgbs50-c2kd"
    info = read(root / "DataSet/sources/rgbs50/freeze.json")
    q = read(directory / "queue.json")
    if not info or not q:
        return [], None
    queue = dict(state=q["status"], active=q.get("current"), observed_at=q["time"])
    aliases = {"optical-train":"train-camera","optical-holdout":"val-camera","train":"train","val":"val"}
    freeze = dict(manifests={k:dict(pairs=info["files"][v]["count"]) for k,v in aliases.items()})
    arms = ("A0","M1","M3","M4")
    names = ["teacher"]+[f"{a}-s{s}" for s in SEEDS for a in arms]
    views = [extract(directory,n,freeze,queue,True) for n in names]
    def score(v):
        return v["latest_val"]["metrics"]["pooled"]["mAP"] if v["latest_val"] else None
    rows, deltas = [], []
    for i, seed in enumerate(SEEDS):
        group = views[1+4*i:5+4*i]
        scores = list(map(score, group))
        diff = scores[3]-scores[0] if None not in (scores[0],scores[3]) else None
        if diff is not None:
            deltas.append(diff)
        rows.append(dict(seed=seed,scores=scores,states=[v["state"] for v in group],delta=diff))
    avg = mean(deltas) if len(deltas)==3 else None
    positive = sum(d>0 for d in deltas)
    completed=sum(score(v) is not None for v in views[1:])
    scales=[]
    extras=[]
    for size in ("S","M","L"):
        if size=="S":
            teacher, student=views[0],views[4]
        else:
            teacher,student=[extract(directory,n,freeze,queue,True)
                             for n in ("teacher-"+size,"M4-"+size+"-s11")]
            extras.extend((teacher,student))
        def cell(v):
            return dict(id=v["id"],state=v["state"],score=score(v))
        scales.append(dict(size=size,teacher=cell(teacher),student=cell(student)))
    views[5:5]=extras
    guard=read(directory/"guard.json",{}) or {}
    if q.get("status")!="completed":
        fresh=time.time()-guard.get("observed_at",0)<90
        for view in views:
            if view["experiment_name"]==queue["active"]:
                view["recovery_mode"]=guard.get("mode") if fresh else "unconfirmed"
    return views, dict(rows=rows,completed=completed,scales=scales,
                       teacher=views[0]["state"],teacher_map=score(views[0]),mean_delta=avg,
                       positive=positive,confirmed_gate=avg is not None and avg>=.01 and positive>=2)


def load_wave7c_rgb(root):
    """Live local monitor for Wave 7C RGBS50 A0-SonarAug-s11 (id: wave7_rgbs50_a0_sonaraug_s11)."""
    directory = root / "runs/rgbs50-c2kd"
    run_name = "A0-SonarAug-s11"
    run = directory / run_name
    q = read(directory / "wave7c_queue.json")
    info = read(root / "DataSet/sources/rgbs50/freeze.json")
    if not info or (not q and not run.exists()):
        return None
    train_count = info["files"]["train"]["count"]
    val_count = info["files"]["val"]["count"]
    epochs = 20
    steps = math.ceil(train_count / BATCH)
    total = epochs * steps
    now = time.time()
    progress = read(run / "progress.json", {}) or {}
    history = read(run / "history.json", []) or []
    summary = read(run / "summary.json", {}) or {}
    signature = read(run / "config.json", {}) or {}
    evaluated = summary.get("primary", {})
    completed = bool(
        summary.get("reloaded")
        and summary.get("updates") == total
        and evaluated.get("frames") == val_count
        and (run / "sonar.pt").is_file()
    )
    results = []
    if completed:
        results.append(dict(
            epoch=epochs, final=True, path=f"{run_name}/{summary['evaluation']}/metrics.json",
            metrics=dict(
                pooled=evaluated,
                per_class={k: dict(mAP=v) for k, v in evaluated.get("per_class_mAP", {}).items()},
            ),
        ))
    q_state = (q or {}).get("status", "stopped")
    stamp = progress.get("observed_at") or (q or {}).get("time") or (run.stat().st_mtime if run.exists() else now)
    phase = progress.get("phase")
    svc = wsl_service(int(now / 10), "rgbs50-wave7c-sonaraug.service")
    error = None
    if completed:
        state = "completed"
    elif q_state == "failed":
        state = "failed"
        error = "Wave 7C 训练失败，请检查 A0-SonarAug-s11.log。"
    elif svc == "active" or (q_state == "running" and now - stamp <= 90):
        state = "training" if phase in ("training", "validating") else "starting"
    else:
        state = "stopped"
        error = "本机服务未运行，可恢复续训。"
    if phase == "validating" and state == "training":
        error = f"正在评测 {progress.get('val_frames', 0)} / {val_count} 帧"
    rows = [
        dict(iter=x["updates"], epoch=x["epoch"], loss=x["total"], lr=x["last_lr"],
             time=x.get("seconds_per_step"), loss_det=x.get("det_s"))
        for x in history
    ]
    current = total if completed else progress.get("updates", 0)
    epoch = epochs if completed else progress.get("epoch", 0)
    last_row = rows[-1] if rows else {}
    last = dict(last_row, loss=progress.get("batch_loss", last_row.get("loss")))
    log_file = directory / f"{run_name}.log"
    logs = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-25:] if log_file.is_file() else []
    cfg = dict(
        model="YOLOX-S", modality="sonar",
        train_images=train_count, val_images=val_count, train_sequences=30, val_sequences=10,
        seed=11, epochs=epochs, batch=BATCH,
        input_summary="640 BGR · 右下补边 · Wave 2 SonarAug (p=0.5)",
        augmentation="Wave 2 SonarAug (p=0.5) + 水平翻转",
        optimizer=dict(type="SGD", lr=0.00125, momentum=0.9, weight_decay=0.0005),
        precision="BF16 前向 · FP32 损失与评测", fresh_coco=True, distillation=False,
        dataset_sha256=signature.get("train"), initialization_sha256=signature.get("initial"),
        clip_grad=dict(max_norm=35), validation_cadence=f"第 {epochs} 轮 · {val_count} 帧",
        test_cfg=dict(score_thr=0.01, nms=dict(iou_threshold=0.65), max_per_img=100),
    )
    return dict(
        id="wave7_rgbs50_a0_sonaraug_s11",
        title="Wave 7C · RGBS50 A0-SonarAug · seed 11",
        experiment_name=run_name,
        state=state,
        scope="current",
        host="本机 WSL · RTX 5060 Ti",
        connected=state in ("training", "starting"),
        observed_at=stamp,
        log_age=max(0, now - stamp) if stamp else None,
        error=error,
        configuration=cfg,
        progress=dict(
            current=current, total=total, epoch=epoch, epochs=epochs,
            percent=100 * current / total, steps_per_epoch=steps,
            seconds_per_iter=last_row.get("time"),
            eta_seconds=(total - current) * last_row["time"] if last_row.get("time") else None,
            in_epoch=current - max(0, epoch - 1) * steps, phase=phase,
            val_frames=progress.get("val_frames"), val_total=val_count,
        ),
        last=last,
        series=rows,
        record_count=len(rows),
        results=results,
        latest_val=results[-1] if results else None,
        logs=logs,
        log_path=f"{run_name}.log",
        timing=dict(
            started_at=(run / "config.json").stat().st_mtime if (run / "config.json").is_file() else None,
            ended_at=stamp if completed else None,
        ),
        gpu=gpu_sample(int(now / 10)) if state in ("training", "starting") else None,
        artifacts=dict(final_checkpoint=completed, raw_export=completed),
    )
