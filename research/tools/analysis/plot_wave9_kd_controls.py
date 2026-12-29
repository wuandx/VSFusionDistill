#!/usr/bin/env python3
"""Generate publication-quality 3-panel attribution figure for Wave 9 (A-E + C1-zs KD controls)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
W9_DIR = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave9-kd-controls"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "figure.dpi": 200,
        "savefig.dpi": 220,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def main() -> None:
    set_style()
    s = json.loads((W9_DIR / "wave9_ae_val1531_summary.json").read_text(encoding="utf-8"))
    assert s["test_content_read"] is False

    fig = plt.figure(figsize=(19.2, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.15, 1.05], wspace=0.35)

    # --- Panel A: 6-Arm Val1531 mAP / AP50 / AP75 (8-seed mean ± SD) ---
    ax1 = fig.add_subplot(gs[0, 0])
    arms = ["A", "B", "C", "D", "E", "C1-zs"]
    arm_lbls = ["A\nSonarAug", "B\nObj-only", "C\nOOR-Mean", "D\nReal-KD", "E\nOOR-Shuf", "C1-zs\nZ-Score"]
    x = np.arange(len(arms))
    w = 0.26
    for idx, (m, col, lbl) in enumerate([
        ("mAP", "#2E7D8A", "mAP@[.5:.95] (Primary)"),
        ("AP50", "#E69F00", "AP50"),
        ("AP75", "#7B68EE", "AP75"),
    ]):
        means = [s["arm_summary"][a][m]["mean_pct"] for a in arms]
        sds = [s["arm_summary"][a][m]["sd_pct"] for a in arms]
        off = (idx - 1) * w
        bars = ax1.bar(x + off, means, w, yerr=sds, capsize=2.5, error_kw={"lw": 0.8}, color=col, edgecolor="#333333", linewidth=0.45, alpha=0.92, label=lbl)
        for bx, mv, sv in zip(x + off, means, sds):
            ax1.text(bx, mv + sv + 0.6, f"{mv:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold" if m == "mAP" else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_lbls, fontsize=8.0)
    ax1.set_ylabel("Val1531 Pooled Score (%) — 8 Seeds")
    ax1.set_ylim(38, 94)
    ax1.set_title("A. All 6 Arms on Val1531 (8 Seeds ± SD)", pad=8)
    ax1.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.2)

    # --- Panel B: Paired 95% CI Forest Plot (mAP primary & AP50 secondary) ---
    ax2 = fig.add_subplot(gs[0, 1])
    c_list = [
        ("D-E", "D − E (PRIMARY)\nReal vs Shuf"),
        ("B-A", "B − A\nObj-only vs Sonar"),
        ("D-B", "D − B\n+Real Cls KD"),
        ("C-B", "C − B\n+OOR Mean Cls"),
        ("D-C", "D − C\nReal vs Mean"),
        ("D-A", "D − A\nFull Orig vs Sonar"),
        ("C1-zs-A", "C1-zs − A\nZ-Score vs Sonar"),
    ]
    y = np.arange(len(c_list))[::-1]
    ax2.axvspan(-1.0, 1.0, color="#2E7D8A", alpha=0.10, label="±1.0 pp mAP equiv. band")
    ax2.axvline(0.0, color="#222222", linewidth=0.9)

    for i, (cid, _) in enumerate(c_list):
        c = s["contrasts"][cid]
        dm, d50 = c["mAP"], c["AP50"]
        # mAP point + CI (upper track)
        ax2.errorbar(
            dm["mean_pp"], y[i] + 0.14,
            xerr=[[dm["mean_pp"] - dm["ci95_pp"][0]], [dm["ci95_pp"][1] - dm["mean_pp"]]],
            fmt="s", color="#184E57" if cid == "D-E" else "#2E7D8A",
            markersize=6.2 if cid == "D-E" else 5.2, linewidth=1.8 if cid == "D-E" else 1.4,
            capsize=3, label="ΔmAP (95% CI)" if i == 0 else None,
        )
        # AP50 point + CI (lower track)
        ax2.errorbar(
            d50["mean_pp"], y[i] - 0.14,
            xerr=[[d50["mean_pp"] - d50["ci95_pp"][0]], [d50["ci95_pp"][1] - d50["mean_pp"]]],
            fmt="o", color="#D97706", markersize=4.8, linewidth=1.2, capsize=2.5,
            label="ΔAP50 (95% CI)" if i == 0 else None,
        )
        ax2.text(dm["ci95_pp"][1] + 0.18, y[i] + 0.14, f"{dm['mean_pp']:+.2f} ({dm['pos_count']}/8)", va="center", fontsize=7.0, color="#184E57", fontweight="bold" if cid == "D-E" else "normal")
        ax2.text(d50["ci95_pp"][1] + 0.18, y[i] - 0.14, f"{d50['mean_pp']:+.2f} ({d50['pos_count']}/8)", va="center", fontsize=6.9, color="#B45309")

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in c_list], fontsize=7.7)
    ax2.set_xlabel("Paired Difference (pp, df=7 95% CI)")
    ax2.set_xlim(-4.2, 8.8)
    ax2.set_ylim(-0.75, 7.2)
    ax2.set_title("B. Paired Contrasts (D−E: INCONCLUSIVE_WIDE_CI)", pad=8)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)

    # --- Panel C: Training Trajectory Mechanistic Probes (C & E arms, 8-seed mean) ---
    ax3 = fig.add_subplot(gs[0, 2])
    eps = [1, 10, 20, 30, 40, 50]
    b_sts = [json.loads((W9_DIR / f"b-obj-only/seed{k}/status.json").read_text()) for k in range(8)]
    c_sts = [json.loads((W9_DIR / f"c-cls-mean/seed{k}/status.json").read_text()) for k in range(8)]
    e_sts = [json.loads((W9_DIR / f"e-cls-shuf/seed{k}/status.json").read_text()) for k in range(8)]

    mm_c = [np.mean([st["grad_probes"][str(ep)]["mismatch"]["bg_mismatch_iou50_frac"] * 100.0 for st in c_sts]) for ep in eps]
    sim_c = [np.mean([st["grad_probes"][str(ep)]["mismatch"]["simota_pos_overlap_frac"] * 100.0 for st in c_sts]) for ep in eps]
    cos_cd_b = [np.mean([st["grad_probes"][str(ep)]["grads"]["conv_cls"]["cos_cls_C_vs_D"] for st in b_sts]) for ep in eps]
    cos_ed_b = [np.mean([st["grad_probes"][str(ep)]["grads"]["conv_cls"]["cos_cls_E_vs_D"] for st in b_sts]) for ep in eps]
    norm_cls = [np.mean([st["grad_probes"][str(ep)]["grads"]["all"]["norm_cls_D"] for st in c_sts]) for ep in eps]

    l1 = ax3.plot(eps, mm_c, "o--", color="#D95F5F", lw=1.8, ms=5.2, label="BG mismatch IoU<0.5 (%)")
    l2 = ax3.plot(eps, sim_c, "s-", color="#2E7D8A", lw=1.8, ms=5.0, label="SimOTA pos overlap (%)")
    l3 = ax3.plot(eps, [v * 100.0 for v in cos_cd_b], "^-", color="#1B9E77", lw=1.7, ms=5.5, label="cos(g_C, g_D) on B (%)")
    ax3.set_xlabel("Training Epoch (64-sample fixed probe)")
    ax3.set_ylabel("Rate / Gradient Cosine (%)", color="#222222")
    ax3.set_ylim(-4, 108)
    ax3.set_xticks(eps)

    ax3_r = ax3.twinx()
    l4 = ax3_r.plot(eps, norm_cls, "d-.", color="#7B68EE", lw=1.7, ms=5.2, label="‖g_cls_D‖_all (right, log)")
    ax3_r.set_yscale("log")
    ax3_r.set_ylabel("‖g_cls_D‖_all (log scale)", color="#5B46C6")
    ax3_r.set_ylim(0.08, 150)
    ax3_r.grid(False)

    ax3.annotate("ep1: cos=0.9996\n‖g_cls‖=68.4", xy=(1, 99.96), xytext=(15, 77),
                 arrowprops=dict(arrowstyle="->", color="#1B9E77", lw=1.0), fontsize=7.2, color="#0F6B4E", fontweight="bold")
    ax3.annotate("ep10–50:\nBG mismatch=0.0%", xy=(10, 0.0), xytext=(17, 16),
                 arrowprops=dict(arrowstyle="->", color="#D95F5F", lw=1.0), fontsize=7.2, color="#A83232", fontweight="bold")

    lines = l1 + l2 + l3 + l4
    ax3.legend(lines, [l.get_label() for l in lines], loc="center right", bbox_to_anchor=(0.99, 0.40), fontsize=7.1, frameon=True, facecolor="white", framealpha=0.94)
    ax3.set_title("C. Training-Trajectory Mismatch & Grad Probes", pad=8)

    fig.suptitle(
        "Wave 9 (UXO SonarAug, 8 Seeds, Val1531): Controlled A–E Offline KD Attribution & Mechanistic Probes (Zero Test Contact)",
        fontsize=11.2, fontweight="bold", y=1.02,
    )
    out_p = W9_DIR / "fig_wave9_ae_attribution.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
