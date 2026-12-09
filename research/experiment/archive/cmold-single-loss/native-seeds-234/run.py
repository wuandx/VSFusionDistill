"""Run and collect the six seed-extension arms using the frozen factorial implementation."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
FACTORIAL = HERE.parent / "factorial"
sys.path.insert(0, str(FACTORIAL))
import manage

REMOTE = "/root/wzl/cmold-native-2091-seeds-234"
manage.REMOTE = REMOTE
manage.TASK = "CMOLDNative2091Seeds234"
manage.HERE = HERE
SEEDS = (2, 3, 4)


def read(path):
    return json.loads(path.read_bytes())


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Frozen source differs at {before!r}")
    return source.replace(before, after)


def install():
    frozen = read(FACTORIAL / "preflight.json")
    originals = {}
    for name, checksum in frozen["files"].items():
        content = (FACTORIAL / name).read_bytes()
        assert sha256(content).hexdigest() == checksum, name
        originals[name] = content.decode()
    parent = HERE.parents[1] / "cmold-reproduction-gap/training/train.py"
    assert sha256(parent.read_bytes()).hexdigest() == frozen["original_worker_sha256"]
    # The old trainer selected a separate resolved config per seed. Both templates differ
    # only in randomness.seed and work_dir; use seed 0's immutable template for new seeds.
    base = replace_once(parent.read_text(encoding="utf-8"), "SOURCE/f'seed-{args.seed}'", "SOURCE/'seed-0'")
    base = replace_once(base, "assert cfg.randomness.seed == args.seed", "assert cfg.randomness.seed == 0\n    cfg.randomness.seed = args.seed\n    assert cfg.randomness.seed == args.seed")
    base_hash = sha256(base.encode()).hexdigest()
    worker = originals["worker.py"].replace("Path('/root/wzl/cmold-gap-2091/train.py')", "ROOT/'train_native.py'")
    worker = replace_once(worker, frozen["original_worker_sha256"], base_hash)
    worker = replace_once(worker, "choices=(0, 1)", "choices=(2, 3, 4)")
    queue = originals["schedule_arms.py"]
    start, end = queue.index("NAMES = "), queue.index("RESERVE_MIB")
    queue = queue[:start] + "NAMES = [f'native-{arm}-{seed}' for seed in (2,3,4) for arm in ('a','c')]\n" + queue[end:]
    queue = queue.replace("total=16", "total=len(NAMES)").replace("all 16 matched arms", "all six matched arms")
    run = originals["run.sh"].replace("/root/wzl/cmold-single-loss-2091", REMOTE)
    preflight = originals["preflight.py"]
    checks = """    reference = base.read(ROOT/'reference.json')
    for key in ('samples','recordings','ledgers','split_sha256','teacher_sha256','configs','torch','cuda'):
        assert report[key] == reference[key], key
    assert gpu.split(',')[:3] == reference['gpu'].split(',')[:3]
    for arm in ('a','c'):
        for seed in (2,3,4):
            configs[f'{arm}-{seed}'] = configs[f'{arm}-0']
    report['template_parent_sha256'] = reference['original_worker_sha256']
    assert base.sha(source/'sonar-data/sonar-val-coco.json') == reference['val725_sha256']
    for name in ('reference.json','train_native.py'):
        report['files'][name] = base.sha(ROOT/name)
"""
    preflight = replace_once(preflight, "    base.save(ROOT/'preflight.json',report)", checks + "    base.save(ROOT/'preflight.json',report)")
    frozen["val725_sha256"] = sha256((FACTORIAL/"val725-coco.json").read_bytes()).hexdigest()
    assert frozen["val725_sha256"] == read(FACTORIAL/"results.json")["gt_sha256"]
    files = {"worker.py":worker, "preflight.py":preflight, "schedule_arms.py":queue,
             "train_native.py":base, "run.sh":run, "protocol.md":(HERE/"protocol.md").read_text(encoding="utf-8"),
             "reference.json":json.dumps(frozen,indent=2)+"\n"}
    with TemporaryDirectory() as temp:
        manage.HERE = Path(temp)
        manage.FILES = tuple(files)
        for name, body in files.items():
            if name.endswith(".py"):
                compile(body, name, "exec")
            (manage.HERE/name).write_bytes(body.encode())
        manage.install()
        (HERE/"preflight.json").write_bytes((manage.HERE/"preflight.json").read_bytes())
    manage.HERE = HERE


def collect():
    import collect as audit
    from pycocotools.coco import COCO
    audit.HERE, audit.REMOTE = HERE, REMOTE
    gt_path = FACTORIAL/"val725-coco.json"
    old = read(FACTORIAL/"results.json")
    assert sha256(gt_path.read_bytes()).hexdigest() == old["gt_sha256"]
    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_path))
    freeze = read(HERE/"preflight.json")
    state = json.loads(manage.bash(f"cat {REMOTE}/queue-status.json"))
    arms = {}
    for name, accepted in state["complete"].items():
        path = audit.arm_archive(name, accepted)
        arms[name] = audit.summarize(name, path, accepted, gt, freeze)
    if len(arms) < 6:
        print("Verified endpoints", sorted(arms), flush=True)
        return
    pairs = []
    for seed in (*SEEDS, 0, 1):
        models = arms if seed in SEEDS else old["arms"]
        a,c = [models[f"native-{arm}-{seed}"] for arm in ("a","c")]
        assert a["order"] == c["order"] and a["initial"] == c["initial"]
        assert a["teacher"] is None and c["teacher"] == freeze["teacher_sha256"]
        epoch = 200 if seed in SEEDS else "200"
        a,c = [model["scores"][epoch]["pooled"] for model in (a,c)]
        pairs.append(dict(seed=seed,a=a,c=c,delta_pp={k:100*(c[k]-a[k]) for k in ("mAP","AP75","AP50")}))
    def summary(rows):
        gains = sorted(r["delta_pp"]["mAP"] for r in rows)
        return dict(n=len(gains), mean=mean(gains), median=median(gains), positive=sum(v>0 for v in gains),
                    worst=min(gains), mean_without_largest=mean(gains[:-1]))
    all_five = summary(pairs)
    adopt = all_five["positive"] >= 4 and all_five["mean"] > 0 and all_five["mean_without_largest"] > 0
    audit.dump(HERE/"results.json", dict(gt_sha256=old["gt_sha256"],arms=arms,pairs=pairs,
               new_three=summary(pairs[:3]),all_five=all_five,adopt_c=adopt))
    def table(rows):
        lines = ["| seed | A mAP (%) | C mAP (%) | C−A mAP（点） | A AP75 (%) | C AP75 (%) | C−A AP75（点） |",
                 "|---:|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            a, c, delta = row["a"], row["c"], row["delta_pp"]
            lines.append(f"| {row['seed']} | {100*a['mAP']:.2f} | {100*c['mAP']:.2f} | {delta['mAP']:+.2f} | "
                         f"{100*a['AP75']:.2f} | {100*c['AP75']:.2f} | {delta['AP75']:+.2f} |")
        return "\n".join(lines)
    def stats(rows):
        s = summary(rows)
        return (f"{s['positive']}/{s['n']} 对增益为正。配对差均值 {s['mean']:+.2f} 点，"
                f"中位数 {s['median']:+.2f} 点，最差 {s['worst']:+.2f} 点。")
    report = ["# Train2091 原生 A/C 配对复验", "## 新增 seed 2、3、4", table(pairs[:3]), stats(pairs[:3]),
              "## 完整五对", table(sorted(pairs,key=lambda r:r["seed"])), stats(pairs),
              f"去掉增益最高的一对后，平均差为 {all_five['mean_without_largest']:+.2f} 点。"
              + ("达到预登记的 C 选用条件。" if adopt else "未达到预登记的 C 选用条件，保留 A 为默认基线。"),
              "各臂按完整 Val725 原框复算 pooled COCOeval，使用第 200 轮 actual raw。"
              "这里衡量固定开发划分上的跨种子波动。[协议](protocol.md) · [原始精度及指纹](results.json)"]
    report_path = HERE/"README.md"
    report_path.with_suffix(".tmp").write_text("\n\n".join(report)+"\n",encoding="utf-8")
    report_path.with_suffix(".tmp").replace(report_path)
    print("Five paired results", all_five, "adopt C", adopt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("install", "start", "status", "collect"))
    action = parser.parse_args().action
    {"install":install, "start":manage.start, "status":manage.status, "collect":collect}[action]()
