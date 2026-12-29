"""Plot label budgets and the preregistered cross-budget recall comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


HERE = Path(__file__).resolve().parent


def plot(report):
    for face in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "Source Han Sans SC"):
        try:
            font_manager.findfont(face, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.family"] = face
        break
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "font.size": 10})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.65), gridspec_kw={"width_ratios": [1.18, 1]})
    for label, title, color, offset in (("supervised", "仅核心监督 · 550 步", "#646c77", -.12),
                                        ("A", "纯声呐自训练 · 1,100 步", "#136989", 0),
                                        ("C", "自训练＋光学 KD · 1,100 步", "#c66425", .12)):
        for i, budget in enumerate((210, 420)):
            x = i + offset
            item = report["means"][f"{label}{budget}"]["AP50"]
            lo, hi = item["ci95"]
            left.vlines(x, lo, hi, color=color, lw=1.8)
            left.hlines([lo, hi], x-.02, x+.02, color=color, lw=1.3)
            left.scatter(x, item["point"], c=color, s=39, zorder=3, label=title if i == 0 else None)
    left.axhline(90, color="#555555", ls="--", lw=1, label="预设目标 90%")
    left.set(xlim=(-.35, 1.35), xticks=[0, 1], xticklabels=["210 张", "420 张"],
             xlabel="可见声呐标注帧", ylabel="Val725 AP50（%）", title="不同标注预算下的检测性能")
    left.legend(loc="upper center", bbox_to_anchor=(.50, -.21), frameon=False, ncol=2, fontsize=8)
    contrast = report["contrasts"]["C210_minus_A420"]
    for i, metric in enumerate(("R50_1", "R50_2", "R50_3")):
        row = contrast[metric]
        lo, hi = row["ci95"]
        right.hlines(i, lo, hi, color="#136989", lw=2)
        right.vlines([lo, hi], i-.07, i+.07, color="#136989", lw=1.4)
        right.scatter(row["point"], i, c="#136989", s=42, zorder=3)
    right.axvline(0, color="#92989d", lw=1)
    right.axvline(-2, color="#8a5734", ls="--", lw=1.3, label="预设召回容差 −2 点")
    right.set(yticks=[0, 1, 2], yticklabels=["炸弹", "迫击炮", "燃烧弹"], ylim=(2.55, -.55),
              xlabel="C210 减 A420 的 R50 差值（百分点）", title="低预算 KD 能否追平高预算纯声呐")
    right.legend(loc="upper center", bbox_to_anchor=(.50, -.21), frameon=False, fontsize=8)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is left else "x", color="#e1e6e9", lw=.65)
    fig.subplots_adjust(left=.08, right=.97, bottom=.32, top=.87, wspace=.33)
    fig.text(.08, .025, "点为三种子平均；线为九条验证录音按类别分层、配对重采样的 95% 区间。", fontsize=9, color="#48515b")
    fig.savefig(HERE / "label-budget-val725.png", dpi=180, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads((HERE / "val725-results.json").read_bytes()))
