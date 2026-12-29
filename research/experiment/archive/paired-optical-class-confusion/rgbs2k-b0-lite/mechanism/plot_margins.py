"""Plot what each fixed B0 candidate needed and what the original camera gate could supply."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


root = Path(__file__).resolve().parent
cases = json.loads((root / "stage1-cases.json").read_bytes())["seeds"]
available = {font.name for font in font_manager.fontManager.ttflist}
for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
    if family in available:
        plt.rcParams["font.family"] = family
        break
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 3, figsize=(13, 5.4), sharex=True)
fig.subplots_adjust(left=.09, right=.985, top=.82, bottom=.22, wspace=.40)
for seed, ax in enumerate(axes):
    rows = [row for row in cases[str(seed)] if row.get("baseline_wrong")]
    positions = np.arange(len(rows))
    gap = [row["required_advantage"] for row in rows]
    cap = [2 * row["oracle_current_w"]["w"] for row in rows]
    observed = [row["true"]["weighted_advantage"] for row in rows]
    for pos, maximum, required in zip(positions, cap, gap):
        ax.plot([maximum, required], [pos, pos], color="#c8d1da", lw=1.5)
    ax.axvline(0, color="#89939c", lw=.8)
    ax.scatter(gap, positions, color="#253a53", s=45, label="正确类需弥补的分差", zorder=3)
    ax.scatter(cap, positions, color="#008474", marker="|", s=145, label="当前门值的理论最大补偿", zorder=4)
    ax.scatter(observed, positions, color="#c25728", marker="D", s=26, label="真配相机的实际补偿", zorder=4)
    ax.set_yticks(positions, [row["sample_id"] for row in rows])
    ax.set_ylim(len(rows)-.5, -.5)
    ax.set_title(f"seed {seed}・{len(rows)} 次错类", loc="left", size=13)
    ax.grid(axis="x", color="#ebeff2")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#89939c")
    ax.tick_params(axis="y", length=0)
fig.suptitle("17 次声呐错类：在原匹配候选框上，光学补偿能否跨过类别分差？", size=15)
fig.supxlabel("正确类别相对原误判类别的 logit 差（负的实际补偿会加大误判优势）", y=.105, size=11)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .005), ncol=3, frameon=False)
fig.savefig(root / "fixed-candidate-margins.png", dpi=170, bbox_inches="tight")
