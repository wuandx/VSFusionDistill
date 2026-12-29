"""Generate publication-quality Wave 8B 4-rung spatial vs. frequency audit charts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
OUT_DIR = ROOT / "runs/uxo-sonar-regime-fusion-lite/wave8b-local-sf-audit"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
})


def make_fig1_ablation_and_ap50(s1: dict, s2: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15, 1.15]})

    # --- Panel A: 4-Rung Blurred/Bokeh Snow Detection (POOLED 3 Unseen Datasets = 7,052 frames) ---
    ax = axes[0]
    rungs = [
        ("R1_global_lap", "R1\nGlobal\nLap"),
        ("R2_global_lap_fft", "R2\nGlobal\nLap+FFT"),
        ("R3_local_spatial", "R3\nLocal\nSpatial\n(0 FFT)"),
        ("R4_local_fft", "R4\nLocal\nFFT\nOnly"),
        ("R4_local_spatial_fft", "R4\nLocal\nSpatial\n+FFT"),
    ]
    x = np.arange(len(rungs))
    w = 0.26
    p_all = s1["four_rung_ladder"]["protocols"]["P_all_snow"]["rungs"]
    p_zs = s1["four_rung_ladder"]["protocols"]["P_zeroshot_blur"]["rungs"]

    v_all_0 = [p_all[k]["datasets"]["POOLED_3DS"]["summary"]["blur6_tpr_at_0fpr_clean6"] * 100 for k, _ in rungs]
    v_all_t0 = [p_all[k]["datasets"]["POOLED_3DS"]["summary"]["blur6_tpr_thr_zero_all"] * 100 for k, _ in rungs]
    v_zs_0 = [p_zs[k]["datasets"]["POOLED_3DS"]["summary"]["blur6_tpr_at_0fpr_clean6"] * 100 for k, _ in rungs]

    b1 = ax.bar(x - w, v_all_0, w, label="P_all: TPR@0%Clean6", color="#1b9e77", edgecolor="white")
    b2 = ax.bar(x, v_all_t0, w, label="P_all: Frozen Train T0", color="#386cb0", edgecolor="white")
    b3 = ax.bar(x + w, v_zs_0, w, label="Zero-Shot Blur: TPR@0%Clean6", color="#d95f02", edgecolor="white")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in rungs], fontsize=8.5)
    ax.set_ylim(0, 130)
    ax.set_ylabel("Blurred/Bokeh Snow Recall (6 variants, %)", fontsize=9.5)
    ax.set_title("(a) 4-Rung Ladder (Pooled 3 Unseen Sets, N=7,052)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # --- Panel B: UXO Val1531 3-Seed Static Pooled COCOeval AP50 ---
    ax = axes[1]
    u = s2["UXO_Val1531_3seed"]["mean_3seed"]
    dinf_u = u["dinf_mean_AP50"]
    conds_u = [
        ("d0", "d0\nClear"),
        ("hard_clahe_sharp", "Hard\nCLAHE"),
        ("d4_dots_only", "d4\nDots"),
        ("snow_blur2p5", "Blur\ns=2.5"),
        ("snow_bokeh_d4", "Bokeh\nd4"),
        ("snow_bokeh_d2", "Bokeh\nd2"),
        ("snow_bokeh_pure", "Bokeh\nPure"),
    ]
    pols = [
        ("raw_dablog", "Raw DA-BLOG", "#7f7f7f"),
        ("R2_codex_hard", "R2 Codex Joint", "#e78ac3"),
        ("R3_local_spatial_T0", "R3 Local Spatial (0 FFT)", "#1b9e77"),
        ("R4_local_fft_T0", "R4 Local FFT Only", "#fc8d62"),
        ("R4_local_spatial_fft_T0", "R4 Local Spatial+FFT", "#386cb0"),
    ]
    xc = np.arange(len(conds_u))
    wp = 0.16
    for pi, (pkey, plbl, col) in enumerate(pols):
        vals = [u["conditions"][ck][pkey]["AP50"] for ck, _ in conds_u]
        ax.bar(xc + (pi - 2) * wp, vals, wp, label=plbl, color=col, edgecolor="white", linewidth=0.4)
    ax.axhline(dinf_u, color="#222222", linestyle="--", linewidth=1.2, label=f"Pure Sonar dinf ({dinf_u:.2f}%)")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in conds_u], fontsize=8.2)
    ax.set_ylim(62, 91)
    ax.set_ylabel("Pooled Val1531 AP50 (%, 3-seed mean)", fontsize=9.5)
    ax.set_title("(b) UXO Val1531 Static AP50 Rescue (Zero Retrain)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True)

    # --- Panel C: RGBS50 Val6518 3-Seed Static Pooled COCOeval full AP50 ---
    ax = axes[2]
    r = s2["RGBS50_Val6518_3seed"]["mean_3seed"]
    dinf_r = r["dinf_full_AP50"]
    conds_r = [
        ("d0", "d0\nClear"),
        ("hard_sharpen", "Hard\nSharp"),
        ("hard_clahe_sharp", "Hard\nCLAHE"),
        ("snow_bokeh_d4", "Bokeh\nd4"),
        ("snow_bokeh_d2", "Bokeh\nd2"),
        ("snow_bokeh_pure", "Bokeh\nPure"),
    ]
    xr = np.arange(len(conds_r))
    for pi, (pkey, plbl, col) in enumerate(pols):
        vals = [r["conditions"][ck][pkey]["full_AP50"] for ck, _ in conds_r]
        ax.bar(xr + (pi - 2) * wp, vals, wp, label=plbl, color=col, edgecolor="white", linewidth=0.4)
    ax.axhline(dinf_r, color="#222222", linestyle="--", linewidth=1.2, label=f"Pure Sonar dinf ({dinf_r:.2f}%)")
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in conds_r], fontsize=8.2)
    ax.set_ylim(19.5, 23.6)
    ax.set_ylabel("Pooled Val6518 full AP50 (%, 3-seed mean)", fontsize=9.5)
    ax.set_title("(c) RGBS50 Val6518 Static AP50 Rescue & Hard-Normal Protection", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "fig_wave8b_4rung_ablation_ap50.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig2_mechanism_and_secondary(s1: dict, s2: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: Pure-Spatial Local Tiling Mechanism (sp_coarse_p20 vs sp_coh_mid_p80) on Unseen 3 Datasets ---
    ax = axes[0]
    arrs = []
    for fn in ("uxo_val1531.npz", "rgbs50_val3945.npz", "rgbs2k_train1576.npz"):
        z = np.load(OUT_DIR / "feature_cache" / fn)
        arrs.append(z["data"])
        conds = z["conditions"].tolist()
        feats = z["features"].tolist()
    pooled = np.concatenate(arrs, axis=0)
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(pooled), size=1200, replace=False)

    i_x = feats.index("sp_coarse_p20")
    i_y = feats.index("sp_coh_mid_p80")
    plot_groups = [
        ("d0", "d0 Clear (3 datasets)", "#1b9e77", "o", 0.35),
        ("d4", "d4 Severe Turbidity", "#66a61e", "^", 0.35),
        ("hard_clahe_sharp", "Hard CLAHE+Sharp", "#386cb0", "s", 0.30),
        ("snow_blur1p5", "Blurred Snow (s=1.5)", "#7570b3", "D", 0.55),
        ("snow_bokeh_d4", "Bokeh Marine Snow (d4)", "#d95f02", "P", 0.55),
        ("snow_bokeh_pure", "Bokeh Pure (0 Gauss)", "#e7298a", "X", 0.55),
    ]
    for ck, lbl, col, mk, al in plot_groups:
        ci = conds.index(ck)
        xv = pooled[sub_idx, ci, i_x]
        yv = pooled[sub_idx, ci, i_y]
        ax.scatter(xv, yv, s=11, c=col, marker=mk, alpha=al, label=lbl, edgecolors="none")
    ax.set_xlabel("Local Tile Coarse-DoG 20th-Pct Floor (sp_coarse_p20, Zero FFT)", fontsize=9.5)
    ax.set_ylabel("Local Tile Structure Tensor Coherence p80 (sp_coh_mid_p80)", fontsize=9.5)
    ax.set_title("(a) Why Local Spatial Tiling + Coherence Separates Blurred/Bokeh Snow", fontsize=10.2, fontweight="bold")
    ax.set_xlim(-0.2, 9.5)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper right", fontsize=8.0, markerscale=1.6, frameon=True)

    # --- Panel B: Where FFT Adds Real Secondary Value (Hard-Normal & Unseen Light-Speck False-Alarm Reduction) ---
    ax = axes[1]
    cases = [
        "RGBS50\nHard Sharp",
        "RGBS50\nHard CLAHE",
        "RGBS2K\nHard CLAHE",
        "UXO\nHard CLAHE",
        "RGBS50\nLight Bokeh(50)",
        "RGBS50\nd2+Mild ISO",
    ]
    cf = s1["codex_frozen_rules_unseen"]
    r3_p = s1["four_rung_ladder"]["protocols"]["P_all_snow"]["rungs"]["R3_local_spatial"]["datasets"]
    r4_p = s1["four_rung_ladder"]["protocols"]["P_all_snow"]["rungs"]["R4_local_spatial_fft"]["datasets"]
    st = s2["anti_shortcut_unseen_stress"]

    r1_vals = [
        cf["RGBS50_Val3945"]["hard_sharpen"]["lap255_rate"] * 100,
        cf["RGBS50_Val3945"]["hard_clahe_sharp"]["lap255_rate"] * 100,
        cf["RGBS2K_Train1576"]["hard_clahe_sharp"]["lap255_rate"] * 100,
        cf["UXO_Val1531"]["hard_clahe_sharp"]["lap255_rate"] * 100,
        st["RGBS50_Val300"]["snow_bokeh_light_d0"]["R1_lap255_rate"] * 100,
        st["RGBS50_Val300"]["d2_mild_iso"]["R1_lap255_rate"] * 100,
    ]
    r2_vals = [
        cf["RGBS50_Val3945"]["hard_sharpen"]["codex_joint_hard_rate"] * 100,
        cf["RGBS50_Val3945"]["hard_clahe_sharp"]["codex_joint_hard_rate"] * 100,
        cf["RGBS2K_Train1576"]["hard_clahe_sharp"]["codex_joint_hard_rate"] * 100,
        cf["UXO_Val1531"]["hard_clahe_sharp"]["codex_joint_hard_rate"] * 100,
        st["RGBS50_Val300"]["snow_bokeh_light_d0"]["R2_codex_hard_rate"] * 100,
        st["RGBS50_Val300"]["d2_mild_iso"]["R2_codex_hard_rate"] * 100,
    ]
    r3_vals = [
        r3_p["RGBS50_Val3945"]["per_condition"]["hard_sharpen"]["rate_thr_zero_all"] * 100,
        r3_p["RGBS50_Val3945"]["per_condition"]["hard_clahe_sharp"]["rate_thr_zero_all"] * 100,
        r3_p["RGBS2K_Train1576"]["per_condition"]["hard_clahe_sharp"]["rate_thr_zero_all"] * 100,
        r3_p["UXO_Val1531"]["per_condition"]["hard_clahe_sharp"]["rate_thr_zero_all"] * 100,
        st["RGBS50_Val300"]["snow_bokeh_light_d0"]["P_all_snow:R3_local_spatial:T0"] * 100,
        st["RGBS50_Val300"]["d2_mild_iso"]["P_all_snow:R3_local_spatial:T0"] * 100,
    ]
    r4_vals = [
        r4_p["RGBS50_Val3945"]["per_condition"]["hard_sharpen"]["rate_thr_zero_all"] * 100,
        r4_p["RGBS50_Val3945"]["per_condition"]["hard_clahe_sharp"]["rate_thr_zero_all"] * 100,
        r4_p["RGBS2K_Train1576"]["per_condition"]["hard_clahe_sharp"]["rate_thr_zero_all"] * 100,
        r4_p["UXO_Val1531"]["per_condition"]["hard_clahe_sharp"]["rate_thr_zero_all"] * 100,
        st["RGBS50_Val300"]["snow_bokeh_light_d0"]["P_all_snow:R4_local_spatial_fft:T0"] * 100,
        st["RGBS50_Val300"]["d2_mild_iso"]["P_all_snow:R4_local_spatial_fft:T0"] * 100,
    ]

    xb = np.arange(len(cases))
    wb = 0.20
    for off, vals, lbl, col in (
        (-1.5 * wb, r1_vals, "R1 Global Lap >=25.5", "#999999"),
        (-0.5 * wb, r2_vals, "R2 Codex Joint", "#e78ac3"),
        (+0.5 * wb, r3_vals, "R3 Local Spatial (0 FFT)", "#1b9e77"),
        (+1.5 * wb, r4_vals, "R4 Local Spatial+FFT", "#386cb0"),
    ):
        bars = ax.bar(xb + off, vals, wb, label=lbl, color=col, edgecolor="white", linewidth=0.4)
        for b in bars:
            h = b.get_height()
            if h >= 0.4:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.5, rotation=90 if h < 18 else 0)
    ax.set_xticks(xb)
    ax.set_xticklabels(cases, fontsize=8.0)
    ax.set_ylim(0, 114)
    ax.set_ylabel("False-Alarm Trigger Rate on Usable/Stress Normals (%)", fontsize=9.2)
    ax.set_title("(b) Secondary FFT Benefit: False-Alarm Suppression on Hard Normals", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "fig_wave8b_spatial_vs_fft_mechanism.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main() -> None:
    s1 = json.loads((OUT_DIR / "stage1_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((OUT_DIR / "stage2_detection_and_stress.json").read_text(encoding="utf-8"))
    make_fig1_ablation_and_ap50(s1, s2)
    make_fig2_mechanism_and_secondary(s1, s2)


if __name__ == "__main__":
    main()
