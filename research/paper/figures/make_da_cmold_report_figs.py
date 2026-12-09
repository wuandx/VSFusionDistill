"""Figures 6-7 for paper/da_cmold_report.md. Reads runs/da-cmold-phase25/multiseed_summary.json (read-only)."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = json.load(open("../../runs/da-cmold-phase25/multiseed_summary.json"))
A = S["aggregated"]
L = ["d0", "d1", "d2", "d3", "d4", "dinf"]
pct = lambda v: [x * 100 for x in v]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
for s in (0, 1):
    a = ax[s]
    b0 = A["b0"]["mAP"]["values"][s] * 100; b1 = A["b1_eq"]["mAP"]["values"][s] * 100
    a.axhline(b0, color="gray", ls="--", label="B0 (sonar only)")
    a.axhline(b1, color="tab:blue", ls="-.", label="B1-eq (sonar, Z-score CMOLD)")
    a.plot(L, [A["m_full_film"]["levels"][l]["mAP"]["values"][s] * 100 for l in L], "o-", color="tab:red", label="M-Full-FiLM")
    a.plot(L, [A["f_learn_film"]["levels"][l]["mAP"]["values"][s] * 100 for l in L], "s-", color="tab:green", alpha=.7, label="F-Learn-FiLM")
    a.set_title(f"seed {s}: Val885 mAP@[.5:.95] (%) vs turbidity level"); a.set_xlabel("camera degradation level"); a.grid(alpha=.3)
ax[0].set_ylabel("mAP (%)"); ax[0].legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.savefig("fig6_phase25_seed_curves.png", dpi=160); plt.close()

fig, ax = plt.subplots(figsize=(6.4, 3.8))
names = ["B0", "B1-eq", "T-Clear-FiLM d0", "M-Full-FiLM d0"]
v = [A["b0"]["mAP"]["values"], A["b1_eq"]["mAP"]["values"], A["t_clear_film"]["d0"]["mAP"]["values"], A["m_full_film"]["levels"]["d0"]["mAP"]["values"]]
w = .35
for s, c in ((0, "tab:blue"), (1, "tab:orange")):
    xs = [i + (s - .5) * w for i in range(4)]
    ys = [x[s] * 100 for x in v]
    ax.bar(xs, ys, w, color=c, label=f"seed {s}")
    for x, y in zip(xs, ys): ax.text(x, y + .3, f"{y:.2f}", ha="center", fontsize=7)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(50, 70); ax.set_ylabel("Val885 mAP (%)")
ax.set_title("Seed sensitivity: B1-eq collapses on seed 1"); ax.legend(); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("fig7_phase25_seed_bars.png", dpi=160)
