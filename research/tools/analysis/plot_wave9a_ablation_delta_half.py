#!/usr/bin/env python3
"""Plot Wave 9A Sensitivity Ablation: Frozen Main (1.0x Delta) vs 0.5x Delta & 4-Factor Mechanism."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
OUT_DIR = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave9a-gspatial-phaseA/ablation-delta-half"
SUMMARY_JSON = OUT_DIR / "ablation_delta_half_summary.json"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 8.0,
        "figure.dpi": 200,
        "savefig.dpi": 220,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def plot_ablation(data: Dict[str, Any]) -> None:
    uxo_sa = data["UXO_Val1531_16models"]["arms"]["B0_SonarAug_8seed"]
    uxo_b0 = data["UXO_Val1531_16models"]["arms"]["B0_8seed"]
    rgbs = data["RGBS50_Val6518_3models"]
    st1 = data["UXO_Val1531_16models"]["g_spatial_stats_1x"]
    st05 = data["UXO_Val1531_16models"]["g_spatial_stats_05x"]

    fig = plt.figure(figsize=(19.2, 5.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.42, 1.05, 1.05], wspace=0.34)

    # --- Panel A: UXO B0-SonarAug (8s) Raw vs 1.0x Delta vs 0.5x Delta ---
    ax1 = fig.add_subplot(gs[0, 0])
    conds_a = [
        ("d0", "d0\nclean"),
        ("hard_clahe_sharp", "CLAHE\nsharp"),
        ("snow_bokeh_d4", "bokeh\nd4"),
        ("snow_bokeh_d2", "bokeh\nd2"),
        ("snow_bokeh_pure", "bokeh\npure"),
        ("snow_clump_d4", "clump\nd4"),
        ("snow_clump_d2", "clump\nd2"),
        ("snow_streak_d4", "streak\nd4*"),
        ("snow_blur2p5", "blur\n2.5*"),
    ]
    x = np.arange(len(conds_a))
    w = 0.26
    raw_v = [uxo_sa["summary_8seed"][c]["raw_AP50"] for c, _ in conds_a]
    v1_v = [uxo_sa["summary_8seed"][c]["v2_1x_AP50"] for c, _ in conds_a]
    v05_v = [uxo_sa["summary_8seed"][c]["v2_05x_AP50"] for c, _ in conds_a]
    dinf = uxo_sa["dinf_AP50_mean"]

    ax1.bar(x - w, raw_v, w, label="Original DA-BLOG (Raw)", color="#D95F5F", edgecolor="#333333", linewidth=0.45, alpha=0.9)
    ax1.bar(x, v1_v, w, label="Frozen Main: 1.0× Δ (Option A)", color="#2E7D8A", edgecolor="#333333", linewidth=0.45, alpha=0.95)
    ax1.bar(x + w, v05_v, w, label="Ablation: 0.5× Δ (tau fixed)", color="#1B9E77", edgecolor="#333333", linewidth=0.45, alpha=0.95)
    ax1.axhline(dinf, color="#222222", linestyle="--", linewidth=1.2, label=f"Pure Sonar d_inf ({dinf:.2f}%)")
    ax1.axvline(1.5, color="#888888", linestyle=":", linewidth=0.9)
    ax1.axvline(6.5, color="#888888", linestyle=":", linewidth=0.9)

    for i, (c, _) in enumerate(conds_a):
        dv = uxo_sa["summary_8seed"][c]["v2_05x_minus_1x_pp"]
        if abs(dv) >= 0.25:
            ax1.text(
                x[i] + w, v05_v[i] + 0.65, f"{dv:+.1f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F6B4E",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in conds_a], fontsize=7.8)
    ax1.set_ylabel("UXO Val1531 AP50 (%) — 8-Seed B0-SonarAug")
    ax1.set_ylim(58, 94)
    ax1.set_title("A. 1.0× Δ vs. 0.5× Δ on UXO B0-SonarAug (8 Seeds)", pad=8)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.6)

    # --- Panel B: 4-Factor Bottleneck Decomposition (UXO Val1531, 0.5x vs 1.0x) ---
    ax2 = fig.add_subplot(gs[0, 1])
    b_conds = [
        ("snow_bokeh_d4", "bokeh_d4"),
        ("snow_bokeh_n150", "bokeh_n150"),
        ("snow_clump_d4", "clump_d4"),
        ("snow_clump_d2", "clump_d2"),
        ("snow_blur1p5", "snow_blur1.5"),
        ("snow_blur2p5", "snow_blur2.5*"),
        ("snow_streak_d4", "streak_d4*"),
        ("snow_bokeh_n50", "bokeh_n50*"),
    ]
    mat = np.zeros((len(b_conds), 5), dtype=np.float32)
    for r_i, (c, _) in enumerate(b_conds):
        fm = st05[c]["factor_means"]
        mat[r_i, 0] = fm["f_floor"]
        mat[r_i, 1] = fm["f_scale"]
        mat[r_i, 2] = fm["f_unif"]
        mat[r_i, 3] = fm["f_coh"]
        mat[r_i, 4] = 1.0 - st05[c]["g_mean"]

    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax2.grid(False)
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            val = mat[r_i, c_i]
            txt_col = "white" if val > 0.62 else "#111111"
            ax2.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold" if c_i == 4 else "normal")
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(["f_floor\n(σ3)", "f_scale\n(ρ3/2)", "f_unif\n(U3)", "f_coh\n(C_mid)", "1−g\n(0.5×Δ)"], fontsize=7.9)
    ax2.set_yticks(range(len(b_conds)))
    ax2.set_yticklabels([lbl for _, lbl in b_conds], fontsize=8.0)
    ax2.set_title("B. 4-Factor Bottleneck Audit (0.5× Δ)", pad=8)

    # --- Panel C: Cross-Base Residual vs Pure Sonar (1.0x vs 0.5x) on Key 4 Targets ---
    ax3 = fig.add_subplot(gs[0, 2])
    c_items = [
        ("UXO SA\nbokeh_d4", uxo_sa["summary_8seed"]["snow_bokeh_d4"]["v2_1x_vs_dinf_pp"], uxo_sa["summary_8seed"]["snow_bokeh_d4"]["v2_05x_vs_dinf_pp"]),
        ("UXO SA\nbokeh_pure", uxo_sa["summary_8seed"]["snow_bokeh_pure"]["v2_1x_vs_dinf_pp"], uxo_sa["summary_8seed"]["snow_bokeh_pure"]["v2_05x_vs_dinf_pp"]),
        ("UXO SA\nclump_d4", uxo_sa["summary_8seed"]["snow_clump_d4"]["v2_1x_vs_dinf_pp"], uxo_sa["summary_8seed"]["snow_clump_d4"]["v2_05x_vs_dinf_pp"]),
        ("UXO B0\nbokeh_d4", uxo_b0["summary_8seed"]["snow_bokeh_d4"]["v2_1x_vs_dinf_pp"], uxo_b0["summary_8seed"]["snow_bokeh_d4"]["v2_05x_vs_dinf_pp"]),
        ("UXO B0\nclump_d4", uxo_b0["summary_8seed"]["snow_clump_d4"]["v2_1x_vs_dinf_pp"], uxo_b0["summary_8seed"]["snow_clump_d4"]["v2_05x_vs_dinf_pp"]),
        ("RGBS50\nbokeh_d4", rgbs["summary_3seed"]["snow_bokeh_d4"]["v2_1x_vs_dinf_full_pp"], rgbs["summary_3seed"]["snow_bokeh_d4"]["v2_05x_vs_dinf_full_pp"]),
        ("RGBS50\nclump_d4", rgbs["summary_3seed"]["snow_clump_d4"]["v2_1x_vs_dinf_full_pp"], rgbs["summary_3seed"]["snow_clump_d4"]["v2_05x_vs_dinf_full_pp"]),
    ]
    yc = np.arange(len(c_items))[::-1]
    hc = 0.34
    v1_res = [it[1] for it in c_items]
    v05_res = [it[2] for it in c_items]
    ax3.barh(yc + hc / 2, v1_res, hc, label="1.0× Δ (Frozen Main)", color="#2E7D8A", edgecolor="#333333", linewidth=0.45)
    ax3.barh(yc - hc / 2, v05_res, hc, label="0.5× Δ (Ablation)", color="#1B9E77", edgecolor="#333333", linewidth=0.45)
    ax3.axvline(0.0, color="#222222", linewidth=0.9)
    ax3.axvline(-0.2, color="#D95F5F", linestyle="--", linewidth=0.9, label="−0.2 pp reference")
    for i, (_, r1, r05) in enumerate(c_items):
        ax3.text(r1 - 0.10, yc[i] + hc / 2, f"{r1:+.2f}", va="center", ha="right", fontsize=7.0, color="#184E57")
        ax3.text(r05 - 0.10 if r05 < 0 else r05 + 0.08, yc[i] - hc / 2, f"{r05:+.2f}", va="center", ha="right" if r05 < 0 else "left", fontsize=7.0, fontweight="bold", color="#0F6B4E")
    ax3.set_yticks(yc)
    ax3.set_yticklabels([it[0] for it in c_items], fontsize=7.8)
    ax3.set_xlabel("Residual vs. Pure Sonar: v2 − d_inf (pp)")
    ax3.set_xlim(-7.2, 0.9)
    ax3.set_title("C. Residual Negative Transfer (19 Models)", pad=8)
    ax3.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.5)

    fig.suptitle(
        "Wave 9A Sensitivity Ablation: Halving Transition Width Δ (0.5× Δ) vs. Frozen Main (1.0× Δ) — Validation Sets Only",
        fontsize=11.3, fontweight="bold", y=1.02,
    )
    out_p = OUT_DIR / "fig_wave9a_ablation_delta_half.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def main() -> None:
    set_style()
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert data.get("test_content_read") is False
    plot_ablation(data)


if __name__ == "__main__":
    main()
