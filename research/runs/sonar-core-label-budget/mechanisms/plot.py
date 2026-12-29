"""Plot the paired component contrasts and the three measured label budgets."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


HERE = Path(__file__).resolve().parent


def plot():
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        try:
            font_manager.findfont(font, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.family"] = font
        break
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False})
    components = json.loads((HERE / "components-results.json").read_bytes())
    budgets = json.loads((HERE / "budgets-results.json").read_bytes())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.8))
    contrasts = ("cls_minus_A", "obj_minus_A", "C_minus_A", "interaction")
    names = ("仅类别 KD", "仅目标性 KD", "双项 KD", "两项交互")
    for i, name in enumerate(contrasts):
        d = components["contrasts"][name]["AP50"]
        left.hlines(i, *d["ci95"], color="#176a72", lw=2.1)
        left.vlines(d["ci95"], i-.08, i+.08, color="#176a72", lw=1.3)
        left.scatter(d["mean"], i, color="#176a72", s=45, zorder=3)
    left.axvline(0, color="#858585", lw=1)
    left.set(yticks=range(4), yticklabels=names, ylim=(3.6,-.55), xlabel="AP50 配对差（百分点）",
             title="拆开光学蒸馏 · 210 张核心标注")
    left.grid(axis="x", alpha=.19)
    for group, name, color, offset in (("A","纯声呐自训练","#365f92",-5),
                                      ("C","自训练＋双项光学 KD","#b95521",5)):
        x, y = [], []
        for size in (210,315,420):
            row = budgets["means"][f"{group}{size}"]["AP50"]
            x.append(size)
            y.append(row["mean"])
            whisker = size + offset
            right.vlines(whisker, *row["ci95"], color=color, lw=1.5)
            right.hlines(row["ci95"], whisker-3, whisker+3, color=color, lw=1.1)
            right.hlines(row["mean"], min(size,whisker), max(size,whisker), color=color, lw=1)
        right.plot(x,y,marker="o",color=color,lw=1.6,label=name)
    right.axhline(90,color="#656565",ls="--",lw=1,label="预设目标 90%")
    right.set(xlim=(186,444),xticks=(210,315,420),xlabel="可用声呐标注帧",ylabel="Val725 AP50（%）",
              title="标注预算 · 三个实际训练档位")
    right.grid(axis="y",alpha=.19)
    right.legend(loc="upper center",bbox_to_anchor=(.5,-.20),frameon=False,fontsize=9,ncol=2)
    fig.subplots_adjust(left=.11,right=.97,top=.88,bottom=.30,wspace=.34)
    fig.text(.06,.02,"点为三种子均值，误差线为九条验证录音分层配对重采样的 95% 区间。左图前三行为相对无 KD 的差，交互为双项效应减去两单项效应之和。",fontsize=8.5)
    fig.savefig(HERE / "budget-mechanisms-val725.png",dpi=185,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


if __name__ == "__main__":
    plot()
