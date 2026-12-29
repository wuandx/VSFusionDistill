#!/usr/bin/env python3
"""Generate publication-quality Phase A summary figures for Wave 9A (DA-BLOG v2 g_spatial)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
OUT_DIR = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA"
SUMMARY_JSON = OUT_DIR / "phaseA_summary.json"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.3,
        "figure.dpi": 200,
        "savefig.dpi": 220,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def plot_fig1_rescue_and_sweep(data: Dict[str, Any]) -> None:
    uxo_sa = data["UXO_Val1531_8seed"]["arms"]["B0_SonarAug_8seed"]
    uxo_b0 = data["UXO_Val1531_8seed"]["arms"]["B0_8seed"]
    uxo_gsp = data["UXO_Val1531_8seed"]["g_spatial_stats"]
    rgbs = data["RGBS50_Val6518_3seed"]

    fig = plt.figure(figsize=(19.0, 5.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.50, 1.05, 1.02], wspace=0.44)

    # --- Panel A: UXO B0-SonarAug 8-seed AP50 (Raw vs DA-BLOG v2) ---
    ax1 = fig.add_subplot(gs[0, 0])
    conds_a = [
        ("d0", "d0\nclean"),
        ("cast", "cast"),
        ("hard_clahe_sharp", "CLAHE\nsharp"),
        ("d0_blur1p5", "blur1.5\nno-snow"),
        ("ood_marine_snow", "pixel\nsnow"),
        ("snow_blur1p5", "snow\nblur1.5"),
        ("snow_blur2p5", "snow\nblur2.5*"),
        ("snow_bokeh_d4", "bokeh\nd4"),
        ("snow_bokeh_d2", "bokeh\nd2"),
        ("snow_bokeh_pure", "bokeh\npure"),
        ("snow_clump_d4", "clump\nd4"),
        ("snow_streak_d4", "streak\nd4*"),
    ]
    x = np.arange(len(conds_a))
    w = 0.37
    raw_vals = [uxo_sa["summary_8seed"][c]["raw_AP50"] for c, _ in conds_a]
    v2_vals = [uxo_sa["summary_8seed"][c]["v2_AP50"] for c, _ in conds_a]
    dinf_sa = uxo_sa["dinf_AP50_mean"]

    ax1.bar(x - w / 2, raw_vals, w, label="Original DA-BLOG (DQE-v2)", color="#D95F5F", edgecolor="#333333", linewidth=0.5, alpha=0.9)
    ax1.bar(x + w / 2, v2_vals, w, label="DA-BLOG v2 (+ g_spatial, 0-param)", color="#2E7D8A", edgecolor="#333333", linewidth=0.5, alpha=0.95)
    ax1.axhline(dinf_sa, color="#222222", linestyle="--", linewidth=1.2, label=f"Pure Sonar d_inf ({dinf_sa:.2f}%)")
    ax1.axvline(3.5, color="#888888", linestyle=":", linewidth=1.0)
    ax1.axvline(6.5, color="#888888", linestyle=":", linewidth=1.0)

    for i, (c, _) in enumerate(conds_a):
        dv = uxo_sa["summary_8seed"][c]["v2_minus_raw_pp"]
        npos = uxo_sa["summary_8seed"][c]["n_pos_of_8"]
        if dv >= 0.3:
            ax1.text(x[i] + w / 2, v2_vals[i] + 0.65, f"+{dv:.1f}\n({npos}/8)", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#184E57")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in conds_a], fontsize=7.6)
    ax1.set_ylabel("Pooled Val1531 AP50 (%) — 8-Seed Mean")
    ax1.set_ylim(58, 97)
    ax1.set_title("A. UXO B0-SonarAug (8 Seeds): Normal vs. Scattering", pad=8)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.8)
    ax1.text(1.5, 94.5, "Normal / Non-Snow", ha="center", fontsize=7.8, color="#333333", style="italic")
    ax1.text(5.0, 94.5, "Classic", ha="center", fontsize=7.8, color="#333333", style="italic")
    ax1.text(9.0, 81.8, "Multi-Pixel & Unseen", ha="center", fontsize=7.8, color="#333333", style="italic")

    # --- Panel B: Paired Delta AP50 across UXO B0-SA (8s), UXO B0 (8s), RGBS50 Full (3s) ---
    ax2 = fig.add_subplot(gs[0, 1])
    conds_b = [
        ("d0", "d0 (clean)"),
        ("hard_clahe_sharp", "CLAHE + sharp"),
        ("snow_bokeh_d4", "bokeh_d4"),
        ("snow_bokeh_d2", "bokeh_d2"),
        ("snow_bokeh_pure", "bokeh_pure"),
        ("snow_clump_d4", "clump_d4 (unseen)"),
        ("snow_streak_d4", "streak_d4 (boundary)"),
    ]
    y = np.arange(len(conds_b))[::-1]
    h = 0.25
    d_sa = [uxo_sa["summary_8seed"][c]["v2_minus_raw_pp"] for c, _ in conds_b]
    d_b0 = [uxo_b0["summary_8seed"][c]["v2_minus_raw_pp"] for c, _ in conds_b]
    d_rg = [rgbs["summary_3seed"][c]["v2_minus_raw_full_pp"] for c, _ in conds_b]

    ax2.barh(y + h, d_sa, h, label="UXO B0-SonarAug (8s)", color="#2E7D8A", edgecolor="#333333", linewidth=0.4)
    ax2.barh(y, d_b0, h, label="UXO B0 (8s)", color="#5B9BD5", edgecolor="#333333", linewidth=0.4)
    ax2.barh(y - h, d_rg, h, label="RGBS50 Full (3s)", color="#E69F00", edgecolor="#333333", linewidth=0.4)
    ax2.axvline(0.0, color="#222222", linewidth=0.9)

    for i in range(len(conds_b)):
        for val, yoff, col, fw in (
            (d_sa[i], h, "#184E57", "bold"),
            (d_b0[i], 0.0, "#255C99", "normal"),
            (d_rg[i], -h, "#9A6700", "normal"),
        ):
            if abs(val) > 0.04:
                if val >= 0:
                    ax2.text(val + 0.16, y[i] + yoff, f"{val:+.2f}", va="center", ha="left", fontsize=7.0, color=col, fontweight=fw)
                else:
                    ax2.text(val - 0.12, y[i] + yoff, f"{val:+.2f}", va="center", ha="right", fontsize=7.0, color=col, fontweight=fw)

    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in conds_b], fontsize=8.0)
    ax2.set_xlabel("Paired ΔAP50 = DA-BLOG v2 − Original (pp)")
    ax2.set_xlim(-1.2, 13.0)
    ax2.set_title("B. Rescue Across 19 Frozen Models", pad=8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # --- Panel C: Particle Density Sweep (n50 -> n500) ---
    ax3 = fig.add_subplot(gs[0, 2])
    sweep_keys = ["snow_bokeh_n50", "snow_bokeh_n150", "snow_bokeh_d4", "snow_bokeh_n300", "snow_bokeh_n500"]
    sweep_n = [50, 150, 220, 300, 500]
    raw_sw = [uxo_sa["summary_8seed"][k]["raw_AP50"] for k in sweep_keys]
    v2_sw = [uxo_sa["summary_8seed"][k]["v2_AP50"] for k in sweep_keys]
    g_sw = [uxo_gsp[k]["g_mean"] for k in sweep_keys]
    tta_v2 = [uxo_sa["summary_8seed"][k]["v2_tta_ge035_mean"] for k in sweep_keys]

    l1 = ax3.plot(sweep_n, raw_sw, "o--", color="#D95F5F", linewidth=1.8, markersize=5.5, label="Original DA-BLOG AP50")
    l2 = ax3.plot(sweep_n, v2_sw, "s-", color="#2E7D8A", linewidth=2.2, markersize=6.0, label="DA-BLOG v2 AP50")
    l3 = ax3.axhline(dinf_sa, color="#222222", linestyle=":", linewidth=1.2, label=f"Pure Sonar d_inf ({dinf_sa:.2f}%)")
    ax3.set_xlabel("Bokeh Particle Count per Frame (on d4)")
    ax3.set_ylabel("UXO B0-SonarAug AP50 (%) — 8 Seeds", color="#184E57")
    ax3.set_ylim(63, 79.5)
    ax3.set_xlim(25, 535)
    ax3.set_xticks(sweep_n)
    ax3.set_xticklabels(["50", "150", "220\n(d4)", "300", "500"])

    ax3_r = ax3.twinx()
    l4 = ax3_r.plot(sweep_n, g_sw, "^-.", color="#E69F00", linewidth=1.7, markersize=5.5, label="Mean g_spatial (right)")
    ax3_r.set_ylabel("Mean g_spatial ∈ [0, 1]", color="#9A6700")
    ax3_r.set_ylim(-0.14, 1.15)
    ax3_r.grid(False)

    offsets = [(35, -0.02, "left"), (12, 0.05, "left"), (0, -0.10, "center"), (0, 0.05, "center"), (-15, 0.05, "right")]
    for (nx, gv, tv), (dx, dy, ha) in zip(zip(sweep_n, g_sw, tta_v2), offsets):
        ax3_r.text(nx + dx, gv + dy, f"g={gv:.2f}\nTTA={tv:.0f}", ha=ha, va="bottom", fontsize=6.8, color="#8A5A00")

    lines = l1 + l2 + [l3] + l4
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc="center right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)
    ax3.set_title("C. Smooth Density Sweep (n=50→500)", pad=8)

    fig.suptitle(
        "Wave 9A Phase A: Zero-Retrain Pure-Physics g_spatial (Train-Normal Calibrated, 0 Snow Exposure, 1.25 ms GPU)",
        fontsize=11.5, fontweight="bold", y=1.02,
    )
    out_p = OUT_DIR / "fig_wave9a_8seed_rescue_and_sweep.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def plot_fig2_cross_dataset(data: Dict[str, Any]) -> None:
    uxo_g = data["UXO_Val1531_8seed"]["g_spatial_stats"]
    rgb_g = data["RGBS50_Val6518_3seed"]["g_spatial_stats"]
    r2k_g = data["RGBS2K_Train1576"]
    uieb = data["UIEB_Real890"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.28})

    # --- Panel A: Normal / Hard-Normal False-Trigger Rate (< 0.99) across 4 Independent Datasets ---
    labels_a = [
        "UXO Val1531\nNormal + Blur",
        "UXO Val1531\nCLAHE+Sharp",
        "RGBS50 Val3945\nNormal + Blur",
        "RGBS50 Val3945\nCLAHE+Sharp",
        "RGBS2K 1576\nRaw d0",
        "RGBS2K 1576\nCLAHE+Sharp",
        "UIEB 890\nRaw 640×360",
        "UIEB 890\nCrop 16:9",
    ]
    rates_a = [
        max(uxo_g[c]["lt_099_rate"] for c in ("d0", "cast", "d1", "d2", "d3", "d4", "d0_blur1p5", "d0_blur2p5")) * 100.0,
        uxo_g["hard_clahe_sharp"]["lt_099_rate"] * 100.0,
        max(rgb_g[c]["lt_099_rate"] for c in ("d0", "cast", "d1", "d2", "d3", "d4", "d0_blur1p5", "d0_blur2p5")) * 100.0,
        rgb_g["hard_clahe_sharp"]["lt_099_rate"] * 100.0,
        r2k_g["d0"]["lt_099_rate"] * 100.0,
        r2k_g["hard_clahe_sharp"]["lt_099_rate"] * 100.0,
        uieb["raw_resize_640x360"]["lt_099_rate"] * 100.0,
        uieb["raw_crop16_9_640x360"]["lt_099_rate"] * 100.0,
    ]
    counts_a = [
        "0/1531",
        f"{uxo_g['hard_clahe_sharp']['lt_099_count']}/1531",
        "0/3945",
        f"{rgb_g['hard_clahe_sharp']['lt_099_count']}/3945",
        f"{r2k_g['d0']['lt_099_count']}/1576",
        f"{r2k_g['hard_clahe_sharp']['lt_099_count']}/1576",
        f"{uieb['raw_resize_640x360']['lt_099_count']}/890\n(g=0.966)",
        f"{uieb['raw_crop16_9_640x360']['lt_099_count']}/890\n(g=0.918)",
    ]
    colors_a = ["#2E7D8A", "#2E7D8A", "#5B9BD5", "#5B9BD5", "#7B68EE", "#7B68EE", "#2CA02C", "#2CA02C"]
    x1 = np.arange(len(labels_a))
    ax1.bar(x1, rates_a, width=0.58, color=colors_a, edgecolor="#333333", linewidth=0.5, alpha=0.9)
    ax1.axhline(1.0, color="#D95F5F", linestyle="--", linewidth=1.0, label="Gate 3 ceiling: RGBS2K < 1.0%")
    ax1.axhline(5.0, color="#999999", linestyle=":", linewidth=1.0, label="Gate 3 ceiling: UIEB < 5.0%")
    for i, (r, ct) in enumerate(zip(rates_a, counts_a)):
        ax1.text(x1[i], r + 0.14, f"{r:.2f}%\n{ct}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if r > 0 else "normal")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_a, rotation=28, ha="right", fontsize=7.7)
    ax1.set_ylabel("Trigger Rate: g_spatial < 0.99 (%)")
    ax1.set_ylim(0, max(5.6, max(rates_a) + 1.4))
    ax1.set_title("A. Normal & Complex-Seabed Protection (4 Datasets)", pad=8)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel B: Cross-Dataset Scattering Attenuation (1 - mean g_spatial) ---
    morphs = ["snow_bokeh_d4", "snow_clump_d4", "snow_blur1p5", "snow_streak_d4"]
    morph_lbls = ["Bokeh d4\n(isotropic defocused)", "Clump d4\n(unseen irregular)", "Snow blur1.5\n(blurred classic)", "Streak d4\n(parallel boundary)"]
    uieb_keys = ["uieb_plus_snow_bokeh_d4", "uieb_plus_snow_clump_d4", "uieb_plus_snow_blur1p5", "uieb_plus_snow_streak_d4"]

    uxo_att = [(1.0 - uxo_g[m]["g_mean"]) * 100.0 for m in morphs]
    rgb_att = [(1.0 - rgb_g[m]["g_mean"]) * 100.0 for m in morphs]
    r2k_att = [(1.0 - r2k_g[m]["g_mean"]) * 100.0 for m in morphs]
    uib_att = [(1.0 - uieb[k]["g_mean"]) * 100.0 for k in uieb_keys]

    x2 = np.arange(len(morphs))
    w = 0.19
    ax2.bar(x2 - 1.5 * w, uxo_att, w, label="UXO Val1531", color="#2E7D8A", edgecolor="#333333", linewidth=0.4)
    ax2.bar(x2 - 0.5 * w, rgb_att, w, label="RGBS50 Val3945", color="#5B9BD5", edgecolor="#333333", linewidth=0.4)
    ax2.bar(x2 + 0.5 * w, r2k_att, w, label="RGBS2K Train1576", color="#7B68EE", edgecolor="#333333", linewidth=0.4)
    ax2.bar(x2 + 1.5 * w, uib_att, w, label="UIEB Real 890 (open sea)", color="#2CA02C", edgecolor="#333333", linewidth=0.4)

    for xi, vals in enumerate(zip(uxo_att, rgb_att, r2k_att, uib_att)):
        for k, v in enumerate(vals):
            off = (-1.5 + k) * w
            ax2.text(xi + off, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.6)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(morph_lbls, fontsize=8.0)
    ax2.set_ylabel("Mean Gate Suppression Strength: 1 − E[g_spatial] (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("B. Identical Zero-Shot Transfer Across 4 Cameras & Open Sea", pad=8)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    out_p = OUT_DIR / "fig_wave9a_4dataset_cross_domain_gspatial.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def main() -> None:
    set_style()
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert data.get("test_content_read") is False
    plot_fig1_rescue_and_sweep(data)
    plot_fig2_cross_dataset(data)


if __name__ == "__main__":
    main()
