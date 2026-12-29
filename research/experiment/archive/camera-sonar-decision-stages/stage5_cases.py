"""Stratified error accounting using frozen stage 2/3/4 routing decisions."""
from collections import Counter
from pathlib import Path
import json

import external
import specificity
import uxo


HERE = Path(__file__).resolve().parent
SIDES = ("camera", "sonar")
ARMS = (*SIDES, "fewest", "hard", "table")
BASES = (*SIDES, "fewest")
GROUPS = {
    "all": "全量", "blank": "相机空且声呐非空",
    "blank_hit": "其中声呐完整列表命中", "conflict": "两端非空且首框类冲突",
    "conflict_hit": "其中声呐首框定位且类别正确",
    "conflict_true_rescue": "其中相机完整列表漏检",
    "conflict_camera_hit": "其中相机完整列表仍命中",
}


def read(name):
    return json.loads((HERE/name).read_bytes())


def groups(cam, son, sonar_top_hit):
    result = ["all"]
    if not cam["n"] and son["n"]:
        result.append("blank")
        if son["hit"]:
            result.append("blank_hit")
    if cam["n"] and son["n"] and cam["top_class"] != son["top_class"]:
        result.append("conflict")
        if sonar_top_hit:
            result += ["conflict_hit", "conflict_camera_hit" if cam["hit"] else "conflict_true_rescue"]
    return result


def uxo_rows():
    decisions = {sid: paired for fold in read("stage3-decisions.json")["levels"]["d0"].values()
                 for sid, donor, paired, cam, shifted in fold["rows"]}
    rows = []
    for line in (HERE/"uxo-frames.jsonl").read_bytes().splitlines():
        f = json.loads(line)
        if f["level"] != "d0":
            continue
        cam,son = (f[k] for k in SIDES)
        rows.append(dict(sample=f["sample"], recording=f["recording"], camera=cam, sonar=son,
                         groups=groups(cam,son,f["sonar_top1"]["hit"]),
                         routes=dict(camera="camera",sonar="sonar",fewest=specificity.fewest(cam,son),
                                     hard=f["hard_source"],table=decisions[f["sample"]])))
    assert len(rows) == len(decisions) == 725 and len({r["recording"] for r in rows}) == 9
    return rows


def rgb_rows(seed, archive, quality, inputs):
    indexes = {v: uxo.coco_index(external.checked_local(inputs[v+"_gt"])) for v in SIDES}
    assert set(archive) == set(indexes["camera"]) == set(indexes["sonar"]) == set(quality)
    ids = {im["id"] for im,_ in indexes["camera"].values()}
    cats = {a["category_id"] for _,a in indexes["camera"].values()}
    arms = inputs["arms"]
    cache = "stage4-camera-predictions.json"
    assert uxo.digest(HERE/cache) == arms["camera_m"]["predictions"]["sha256"]
    predictions = {"camera":external.score_filtered(read(cache),ids,cats), "sonar":external.score_filtered(
        external.checked_local(arms["sonar_a_"+seed]["predictions"]),ids,cats)}
    rows = []
    for sid,prior in sorted(archive.items()):
        f = dict(sample=sid,recording=None)
        for v in SIDES:
            im,annotation = indexes[v][sid]
            det = predictions[v][im["id"]]
            f[v] = uxo.measure(det,annotation,v)
            assert (f[v]["hit"],f[v]["fp"]) == (prior["arms"][v]["hit"],prior["arms"][v]["fp"])
            assert all(f[v][k] == prior["features"][v][k] for k in ("n","top_class","gap"))
            if v == "sonar":
                sonar_top_hit = uxo.measure(det[:1],annotation,v)["hit"]
        f["groups"] = groups(f["camera"],f["sonar"],sonar_top_hit)
        f["routes"] = dict(camera="camera",sonar="sonar",fewest=prior["arms"]["fewest"]["view"],
                           hard=quality[sid]["view"],table=prior["arms"]["uxo_transfer"]["view"])
        rows.append(f)
    assert len(rows) == 210
    return rows


def statistics(rows):
    result = {}
    for key in GROUPS:
        samples = [r for r in rows if key in r["groups"]]
        values = {}
        for arm in ARMS:
            tp = fp = 0
            diffs = {base:Counter(g=0,l=0,fp_added=0,fp_removed=0) for base in BASES}
            for r in samples:
                selected = r[r["routes"][arm]]
                tp += selected["hit"]
                fp += selected["fp"]
                for base in BASES:
                    diffs[base].update(external.differences(r[r["routes"][base]],selected))
            values[arm] = dict(tp=tp,fn=len(samples)-tp,fp=fp,versus=diffs)
        for row in values.values():
            for base,d in row["versus"].items():
                assert row["tp"]-values[base]["tp"] == d["g"]-d["l"]
                assert row["fp"]-values[base]["fp"] == d["fp_added"]-d["fp_removed"]
        result[key] = dict(n=len(samples),arms=values)
    assert result["conflict_hit"]["n"] == result["conflict_true_rescue"]["n"]+result["conflict_camera_hit"]["n"]
    return result


def cohort(rows, expected, with_recordings=False):
    total = statistics(rows)
    for arm,val in expected.items():
        actual = total["all"]["arms"][arm]
        assert (actual["tp"],actual["fp"]) == (val["tp"],val["fp"])
    recs = None
    if with_recordings:
        recs = {rec:statistics([r for r in rows if r["recording"]==rec])
                for rec in sorted({r["recording"] for r in rows})}
        for k in GROUPS:
            assert sum(c[k]["n"] for c in recs.values()) == total[k]["n"]
    cases = {r["sample"]:dict(groups=r["groups"][1:],routes=r["routes"],recording=r["recording"],
                            views={v:{k:r[v][k] for k in ("n","top_class","hit","fp")} for v in SIDES})
             for r in rows if len(r["groups"])>1}
    return dict(pooled=total,by_recording=recs,case_members=cases)


def render(data):
    out = ["# 实拍开发帧上的声呐补位与类别冲突", "",
           "2026-12-11。独立新录音成绩单列 N/A。以下是已见开发帧按冻结协议复算的实际选路得失。", "",
           "[执行口径](stage5-dev-protocol.md) · [全部分母、逐录音得失与案例 ID](stage5-dev-cases.json)", "",
           "| 子集 | UXO d0 | RGBS2K seed 0 | RGBS2K seed 1 |", "|---|---:|---:|---:|"]
    for key,label in GROUPS.items():
        out.append("| "+label+" | "+" | ".join(str(c["pooled"][key]["n"]) for c in data.values())+" |")
    out += ["", "UXO 的 17 次有利冲突来自两条录音，120653 有 9 次、120912 有 8 次。两端都报框时，少框在这 17 帧消除 17 个 FP，冻结决策表消除 16 个。相机列表均已有正确框，新增召回为 0。",
            "", "RGBS2K 的两个种子在同一圆柱帧 Cylinder_081 由少框补回，相机没有过线框，硬切与迁移表均继续选相机。在同一轮胎帧 Tire_044，双方各有一框、相机报圆柱、声呐正确报轮胎。质量硬切在两种子均多命中 1 个并少 1 个 FP；少框平手选相机，迁移表也选相机。种子 1 还有相机无框的 Sphere_88，声呐非空但没有合格正确框。下面全量行保留规则错选的代价。"]
    out += ["", "## 两种机会与实际增失", "",
            "每格按救回 / 丢失 / 新增 FP / 消除 FP 排列。按全量固定的较强单模是相机。UXO 使用逐录音留一选路，外部用冻结表。相对纯声呐的差值及两个首框冲突子类的完整明细见 JSON。", "",
            "| 数据 | 子集（帧数） | 少框对相机 | 硬切对相机 | 表对相机 | 硬切对少框 | 表对少框 |",
            "|---|---|---|---|---|---|---|"]
    pairs = [("fewest","camera"),("hard","camera"),("table","camera"),("hard","fewest"),("table","fewest")]

    def cells(group):
        deltas = [group["arms"][a]["versus"][base] for a,base in pairs]
        return " | ".join("/".join(str(d[k]) for k in ("g","l","fp_added","fp_removed")) for d in deltas)

    for title,c in data.items():
        for key in ("all","blank_hit","conflict_hit","conflict_true_rescue","conflict_camera_hit"):
            g = c["pooled"][key]
            out.append(f"| {title} | {GROUPS[key]}（{g['n']}） | "+cells(g)+" |")
    out += ["", "## UXO 各开发录音", "",
            "三项机会数依次为“相机空且声呐命中 / 首类冲突且声呐首框命中 / 其中相机整份列表漏”。后五列是各录音全量帧的差，逐组差保存在 JSON。", "",
            "| 录音 | 总帧 | 三项机会数 | 少框对相机 | 硬切对相机 | 表对相机 | 硬切对少框 | 表对少框 |",
            "|---|---:|---|---|---|---|---|---|"]
    for rec,c in data["UXO d0"]["by_recording"].items():
        counts = "/".join(str(c[k]["n"]) for k in ("blank_hit","conflict_hit","conflict_true_rescue"))
        out.append(f"| {rec} | {c['all']['n']} | {counts} | "+cells(c["all"])+" |")
    out += ["", "RGBS2K 两声呐种子共用相同帧和相机。开发字段是类别目录，不能按录音分层。两套参照均为每帧一个已标物体，无连续空场时长或多物跨端实例分母。"]
    (HERE/"stage5-dev-cases.md").write_text("\n".join(out)+"\n",encoding="utf-8")


def main():
    s2 = read("stage2.json")["pooled"]["d0"]
    s3 = read("stage3.json")["pooled"]["d0"]["paired"]
    s4 = read("stage4.json")
    quality = read("stage4-quality.json")
    expected = dict(camera=s2["camera"],sonar=s2["sonar"],fewest=s2["fewer"],hard=s2["hard"],table=s3)
    data = {"UXO d0":cohort(uxo_rows(),expected,True)}
    for seed,archive in read("stage4-frames.json").items():
        prior = s4["results"][seed]["pooled"]
        expected = {v:prior[v] for v in (*SIDES,"fewest")}
        expected.update(table=prior["uxo_transfer"],hard=quality["methods"][seed])
        data["RGBS2K "+seed] = cohort(rgb_rows(seed,archive,quality["by_sample"],
                                              s4["frozen_prediction_and_gt_sources"]),expected)
    inputs = ("stage5-dev-protocol.md","stage5_cases.py","uxo-frames.jsonl","stage2.json","stage3.json",
              "stage3-decisions.json","stage4.json","stage4-frames.json","stage4-camera-predictions.json",
              "stage4-quality.json")
    uxo.save(HERE/"stage5-dev-cases.json",dict(source_sha256={k:uxo.digest(HERE/k) for k in inputs},
             independent_recording_results=None,score=0.5,native_iou=0.5,cohorts=data))
    render(data)


if __name__=="__main__":
    main()
