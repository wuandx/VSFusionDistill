"""Turn completed checkpoints and independent scores into the next stage's instructions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


SEEDS = (0, 1, 2)


def load(path):
    return json.loads(path.read_bytes())


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        stream.write(content.rstrip() + "\n")
        temp = Path(stream.name)
    os.replace(temp, path)


def pct(value):
    return "无分母" if value is None else f"{value * 100:.2f}%"


def completed(folder, freeze):
    done = folder / "complete.json"
    if not done.exists():
        return None
    record = load(done)
    if record["freeze_sha256"] != freeze:
        raise ValueError(f"Checkpoint has a different split: {done}")
    return record


def curve(folder):
    return "、".join(f"第{row['epoch']}轮 {pct(row['val']['AP50'])}"
                     for row in load(folder / "history.json") if "val" in row)


def frontend_summary(root, folder, record):
    output = folder / "frontend-errors.json"
    if not output.exists():
        subprocess.run([sys.executable, "-B", str(root / "train/frontend_errors.py"),
                        "--root", str(root), "--run", str(folder), "--device", "cuda:0"], check=True)
    data = load(output)
    modality = "camera" if folder.name == "camera" else "sonar"
    gt_digest = hashlib.sha256((root / f"data/{modality}-val.json").read_bytes()).hexdigest()
    if (data["modality"] != modality or data["raw_sha256"] != record["raw_sha256"] or
            data["freeze_sha256"] != record["freeze_sha256"] or data["gt_sha256"] != gt_digest):
        raise ValueError(f"Frontend error evidence has different inputs: {output}")
    labels = (("all", "全体"), ("complex_shared_multiclass", "双端共享多类子组"))
    pieces = []
    for key, name in labels:
        group = data["groups"][key]
        pieces.append(f"{name}在 {group['gt']} 个本端区域中定位 {group['localized']} 个，"
                      f"其中错类 {group['wrong_class']} 个，未匹配预测 {group['unmatched_predictions']} 个")
    return "。".join(pieces) + "。"


def file_sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def export_fingerprints(folder, record):
    cache = record["cache_sha256"]
    for name in ("a", "b", "b-shuf"):
        if file_sha256(folder / (name + ".npz")) != cache[name]:
            raise ValueError(f"Export cache differs from export.json: {folder}/{name}.npz")
    fingerprints = {}
    for arm, name, binary in (("baseline", "a", "a"), ("fusion", "b", "b"),
                              ("no_rgb", "b_no_rgb", "a"), ("shuffled", "b-shuf", "b-shuf")):
        path = folder / (name + ".json")
        manifest = load(path)
        if manifest["format"] != "raw-yolox-npz-v1" or manifest["npz_file"] != binary + ".npz":
            raise ValueError(f"Unexpected exported candidate file or format: {path}")
        fingerprints[arm] = {"sha256": file_sha256(path), "npz_sha256": cache[binary]}
    return fingerprints


def evaluate(root, output, seeds, digest, fingerprints):
    gt_hash = file_sha256(root / "data/sonar-val.json")

    def current(score):
        sources = score.get("inputs", {})
        if (score.get("manifest_sha256") != digest or score.get("gt_sha256") != gt_hash
                or score.get("mode") != "raw" or set(sources) != set(map(str, seeds))):
            return False
        for seed in seeds:
            arms = sources[str(seed)]
            if set(arms) != set(fingerprints[seed]):
                return False
            for arm, expected in fingerprints[seed].items():
                if any(arms[arm].get(k) != v for k, v in expected.items()):
                    return False
        return True

    if output.exists():
        try:
            score = load(output)
        except json.JSONDecodeError:
            score = {}
        if isinstance(score, dict) and current(score):
            return score
    command = [sys.executable, "-B", str(root / "eval/evaluate.py"),
               "--gt", str(root / "data/sonar-val.json"),
               "--frames", str(root / "data/freeze.json"), "--out", str(output)]
    for seed in seeds:
        export = root / "runs" / f"seed-{seed}" / "export"
        command.extend(["--seed", str(seed), "--baseline", str(export / "a.json"),
                        "--fusion", str(export / "b.json"), "--no-rgb", str(export / "b_no_rgb.json"),
                        "--shuffled", str(export / "b-shuf.json")])
    subprocess.run(command, check=True)
    score = load(output)
    if not current(score):
        raise ValueError(f"Score inputs disagree with verified export: {output}")
    return score


def mean(values):
    return sum(values) / len(values) if values and all(v is not None for v in values) else None


def points(value):
    return "无法估计" if value is None else f"{value * 100:+.2f} 个百分点"


def interval_text(group):
    result = group["fusion_vs_baseline_intervals"]
    if "metrics" in result:
        parts = []
        for key, title in (("delta_AP50", "ΔAP50"), ("net_correction_rate", "净纠错率")):
            metric = result["metrics"][key]
            bounds = metric["percentile_95"]
            interval = "无法估计" if bounds is None else f"[{pct(bounds[0])}, {pct(bounds[1])}]"
            parts.append(f"{title} {interval}（{metric['valid_draws']}/{result['draws']} 次有效）")
        return "按录音配对重采样的 95% 区间为 " + "，".join(parts) + "。"
    reasons = {
        "unavailable: independent recording split not verified": "未核实独立录音身份",
        "unavailable: fewer than two independent recordings": "独立录音少于两个",
        "unavailable: requires all three registered seeds 0, 1, 2": "三个预注册种子尚未齐备",
        "no eligible frames": "子组没有入选帧",
    }
    return "录音级 95% 区间无法估计，" + reasons.get(result["status"], result["status"]) + "。"


def scoring_handoff(score, seeds, online):
    lines = ["# 独立评分完成 · 交给结果复核", "",
             "AP50 使用各类正常检测结果。定位、纠错和误报采用冻结的 score≥0.25 操作点。"]
    for key, name in (("all", "全体"), ("complex_shared_multiclass", "双端共享多类")):
        group = score["groups"][key]
        lines += ["", f"## {name} · {group['frames']} 帧", ""]
        for seed in seeds:
            row = group["seedwise"][str(seed)]
            a, b, sh = (row["arms"][k] for k in ("baseline", "fusion", "shuffled"))
            c = row["comparisons_to_baseline"]["fusion"]
            p = row["true_vs_shuffled"]
            lines.append(
                f"- seed {seed}。A / B真配 / B错配 AP50 为 {pct(a['AP50'])} / {pct(b['AP50'])} / {pct(sh['AP50'])}。"
                f"真配相比 A 的 ΔAP50 为 {points(c['delta_AP50'])}，净纠错率为 {pct(c['net_correction_rate'])}。"
                f"A→B 共同定位 {c['common_localized']} 个，错→对 {c['wrong_to_correct']}，对→错 {c['correct_to_wrong']}，"
                f"双对 {c['both_correct']}，双错 {c['both_wrong']}；仅A {c['baseline_only']}、仅B {c['comparison_only']}、"
                f"都漏 {c['both_missed']}。定位召回 {a['localized']}/{a['gt']} → {b['localized']}/{b['gt']}，"
                f"正确类召回 {a['correct']}/{a['gt']} → {b['correct']}/{b['gt']}，未匹配框 {a['unmatched_predictions']} → "
                f"{b['unmatched_predictions']}，计入错类的误报 {a['class_false_positives']} → {b['class_false_positives']}。"
                f"错配→真配的错→对 / 对→错为 {p['wrong_to_correct']} / {p['correct_to_wrong']}，"
                f"ΔAP50 为 {points(p['delta_AP50'])}。")
            if a["empty_frames"]:
                rates = " / ".join(f"{arm['false_alarms_per_empty_frame']:.2f}" for arm in (a, b, sh))
                flagged = " / ".join(str(arm["empty_alarm_frames"]) for arm in (a, b, sh))
                lines.append(f"  {a['empty_frames']} 张空帧上，A / B真配 / B错配的误报框数均值为 {rates} 个/帧，"
                             f"发生误报的空帧数为 {flagged}。")
            elif seed == seeds[0]:
                lines.append("  本组有 0 张空帧，空帧误报率无法估计。")
            if key == "all":
                parts = []
                for arm, result in (("baseline", a), ("fusion", b)):
                    trained = online[seed][arm]
                    delta = None if trained is None or result["AP50"] is None else result["AP50"] - trained
                    parts.append(points(delta))
                lines.append("  全体帧独立 AP50 减在线末轮 AP50，A / B真配分别为 " + " / ".join(parts) + "。")
        if len(seeds) == len(SEEDS):
            rows = [group["seedwise"][str(seed)] for seed in seeds]
            arms = [pct(mean([row["arms"][arm]["AP50"] for row in rows]))
                    for arm in ("baseline", "fusion", "shuffled")]
            fusion = group["equal_seed_mean"]["fusion"]
            paired = [r["true_vs_shuffled"] for r in rows]
            lines += ["", "三种子等权均值（每个种子在本组单独评分）。A / B真配 / B错配 AP50 为 "
                      + " / ".join(arms) + f"。真配相比 A 的 ΔAP50 为 {points(fusion['delta_AP50'])}，"
                      f"净纠错率为 {pct(fusion['net_correction_rate'])}。真配相比错配的 ΔAP50 为 "
                      f"{points(mean([p['delta_AP50'] for p in paired]))}，净纠错率为 "
                      f"{pct(mean([p['net_correction_rate'] for p in paired]))}。"]
        lines += ["", interval_text(group)]
    lines += ["", "**下一阶段提示词**", "",
              "> 按上述种子和子组逐项解释。先用逐目标记录核对净纠错与全体召回，再核对真配相对错配的方向、逐类正例和误报。"
              "写出观察支持或削弱哪一部分假设。优先检查共同定位错类事件是否足够。缺少真实录音身份时只陈述这批水池开发帧上的现象。"]
    return "\n".join(lines)


def update(root):
    root = root.resolve()
    digest = hashlib.sha256((root / "data/freeze.json").read_bytes()).hexdigest()
    reports = root / "stage-reports"
    runs = root / "runs"
    cam = completed(runs / "camera", digest)
    if cam:
        cam_errors = frontend_summary(root, runs / "camera", cam)
        write(reports / "02-camera.md",
              f"# 光学前端完成 · 交给声呐对照\n\n光学 YOLOX-S 完成 {cam['epochs']} 轮、{cam['updates']} 次更新，"
              f"末轮光学 AP50 为 {pct(cam['raw_validation']['AP50'])}，权重 SHA-256 为 `{cam['raw_sha256']}`。"
              f"开发曲线为 {curve(runs / 'camera')}。{cam_errors}\n\n**下一阶段提示词**\n\n"
              f"> 固定这份光学末轮权重。在同一训练成员上正常训练三个纯声呐 B0。分别给出每十轮声呐 AP50、末轮更新数与权重指纹。"
              "两端各用自己的区域真值，光学 AP50 只作为识别条件参照。")
    scored = []
    fingerprints = {}
    online = {}
    for seed in SEEDS:
        folder = runs / f"seed-{seed}"
        b0 = completed(folder / "b0", digest)
        lite = completed(folder / "lite", digest)
        if not (cam and b0):
            continue
        b0_errors = frontend_summary(root, folder / "b0", b0)
        write(reports / f"02-to-03-seed-{seed}.md",
              f"# 前端完成 · 交给 seed {seed} 的 Lite\n\n声呐 B0 完成 {b0['epochs']} 轮、{b0['updates']} 次更新。"
              f"声呐开发 AP50 为 {curve(folder/'b0')}。声呐独立计数为：{b0_errors}\n\n"
              f"光学末轮 AP50 为 {pct(cam['raw_validation']['AP50'])}。光学独立计数为：{cam_errors}"
              f"\n\n**下一阶段提示词**\n\n> 以声呐 `{b0['raw_sha256']}` 和光学 `{cam['raw_sha256']}` "
              "这两份末轮权重训练 Lite，保持两个前端冻结。只更新 DQE-v2 和 BayesianLogOddsGate，登记实际可训练参数与更新数。"
              "复核上述本端错类数，确认可纠正的空间。在两臂共同定位的声呐目标上评价净纠错，保留声呐学习曲线供收敛审查。")
        if not lite:
            continue
        identity = load(folder / "lite/identity.json")
        if identity["frozen_sonar"] != b0["raw_sha256"] or identity["frozen_camera"] != cam["raw_sha256"]:
            raise ValueError("Lite and frontend checkpoint identities disagree")
        write(reports / f"03-to-04-seed-{seed}.md",
              f"# Lite 完成 · 交给 seed {seed} 的独立评分\n\n融合更新 {lite['updates']} 次、"
              f"共 {lite['epochs']} 轮，可训练参数 {lite['trainable_params']:,}。"
              f"在线末轮 AP50 为 {pct(lite['raw_validation']['AP50'])}，B0 为 {pct(b0['raw_validation']['AP50'])}。"
              f"\n\n**下一阶段提示词**\n\n> 重载 Lite `{lite['raw_sha256']}` 与 B0 `{b0['raw_sha256']}`，"
              "检查两前端参数、每帧缺 RGB 输出与 B0 是否一致。导出三套原始候选和错配映射，独立复算 AP50、共同定位四格、"
              "全体召回与误报。记录与在线分数的差距。")
        export_path = folder / "export/export.json"
        if export_path.exists():
            export = load(export_path)
            if (export["b0_sha256"] != b0["raw_sha256"] or export["lite_sha256"] != lite["raw_sha256"]
                    or export["frozen_camera_sha256"] != cam["raw_sha256"]
                    or not export["frozen_sonar_all_tensors_identical"] or not export["frozen_camera_all_tensors_identical"]
                    or export["self_pairs"] or export["same_block_pairs"] or export["no_rgb_maxabs"] != 0):
                raise ValueError("Export did not pass paired-input checks")
            fingerprints[seed] = export_fingerprints(export_path.parent, export)
            online[seed] = {"baseline": b0["raw_validation"]["AP50"], "fusion": lite["raw_validation"]["AP50"]}
            score = evaluate(root, folder / "scores.json", [seed], digest, fingerprints)
            write(reports / f"04-review-seed-{seed}.md", scoring_handoff(score, [seed], online))
            scored.append(seed)
    if scored == list(SEEDS):
        combined = evaluate(root, runs / "scores-three-seeds.json", scored, digest, fingerprints)
        write(reports / "04-three-seed-review.md", scoring_handoff(combined, scored, online))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    update(parser.parse_args().root)
