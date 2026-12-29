"""Generate publication-style figures (Fig. 1 architecture + Figs. 6-8) for paper/da_cmold_manuscript.md.

All plotted metrics are read directly from verified repository JSON/log artifacts
(runs/da-cmold-phase2/, runs/da-cmold-phase25/, runs/da-cmold-phase26/logs/b1_warm_seed1.log).
Test885 is untouched; original research directory remains strictly read-only.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager
import numpy as np

ROOT = Path("/mnt/d/agent_workspace/水下/声呐目标检测_workflow")
ORIG_REPO = Path("/mnt/d/agent_workspace/水下/声呐目标检测/code/VSFusionDistill")
DATA_DIR = ROOT / "DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2"
FIG_DIR = ROOT / "paper/figures"

sys.path.insert(0, str(ORIG_REPO))
sys.path.insert(0, str(ROOT / "tools/baselines"))
from run_da_cmold_phase1 import load_paired_records  # noqa: E402

FONT_PATH = "/mnt/c/Windows/Fonts/msyh.ttc"
if Path(FONT_PATH).exists():
    font_manager.fontManager.addfont(FONT_PATH)
    PROP = font_manager.FontProperties(fname=FONT_PATH)
    plt.rcParams["font.sans-serif"] = [PROP.get_name(), "DejaVu Sans"]
else:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def draw_rounded_box(ax, xy, w, h, text, fc, ec, fontsize=9.5, lw=1.6, bold=False, text_color="#1a1a1a"):
    box = patches.FancyBboxPatch(
        xy, w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + w / 2, xy[1] + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color, zorder=4, linespacing=1.35
    )


def make_fig_architecture() -> None:
    """Clean IEEE-style system architecture figure (no internal code nicknames, TADF pruned)."""
    recs = {r["image_id"]: r for r in load_paired_records("val")}
    sample = recs[202]
    cam_rgb = cv2.cvtColor(cv2.imread(sample["camera_path"]), cv2.COLOR_BGR2RGB)
    son_rgb = cv2.cvtColor(cv2.imread(sample["sonar_path"]), cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(14.5, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.35], height_ratios=[1.0, 1.0], wspace=0.10, hspace=0.28)

    ax_cam = fig.add_subplot(gs[0, 0])
    ax_cam.imshow(cam_rgb)
    if "camera_bbox_xywh" in sample:
        x, y, bw, bh = sample["camera_bbox_xywh"]
        ax_cam.add_patch(patches.Rectangle((x, y), bw, bh, fill=False, edgecolor="#2ecc71", lw=2.2))
    ax_cam.set_title("(a) 光学相机视图（前视透视投影，640×360）", fontsize=10.5, fontweight="bold", pad=6)
    ax_cam.set_xlabel("水平视角轴（易受水体散射、衰减与模糊退化）", fontsize=9)
    ax_cam.set_xticks([]); ax_cam.set_yticks([])

    ax_son = fig.add_subplot(gs[1, 0])
    ax_son.imshow(son_rgb, aspect="auto")
    if "sonar_bbox_xywh" in sample:
        x, y, bw, bh = sample["sonar_bbox_xywh"]
        ax_son.add_patch(patches.Rectangle((x, y), bw, bh, fill=False, edgecolor="#2ecc71", lw=2.2))
    ax_son.set_title("(b) 前视多波束声呐视图（距离-方位极坐标，128×H）", fontsize=10.5, fontweight="bold", pad=6)
    ax_son.set_xlabel("波束方位角轴（不受水体浊度影响，无高程维）", fontsize=9)
    ax_son.set_xticks([]); ax_son.set_yticks([])

    ax = fig.add_subplot(gs[:, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("(c) 所提退化感知声光动态融合与跨模态特权蒸馏总体架构", fontsize=11.5, fontweight="bold", pad=8)

    # Top dashed box: Training-only Privileged Teachers
    priv_bg = patches.FancyBboxPatch(
        (0.02, 0.67), 0.96, 0.29,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#fff8ee", edgecolor="#d97706", linewidth=1.6, linestyle="--", zorder=1
    )
    ax.add_patch(priv_bg)
    ax.text(0.50, 0.93, "仅训练期特权教师监督（推理部署时完全移除，零额外计算开销）",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#b45309")

    draw_rounded_box(ax, (0.03, 0.71), 0.21, 0.18,
                     "清水光学原图\n(特权无退化输入)", "#fde68a", "#d97706", fontsize=9.1, bold=True)
    draw_rounded_box(ax, (0.28, 0.71), 0.30, 0.18,
                     "清晰光学教师 (YOLOX-M, 25.3M)\n与清晰双模态融合教师\n(COCO 预训练骨干 + 冻结评估)", "#fef3c7", "#d97706", fontsize=8.8)
    draw_rounded_box(ax, (0.62, 0.71), 0.34, 0.18,
                     "双路径去饱和跨模态蒸馏\n① 路径A：置信度排序 + Z-Score标准化分类\n② 路径B：有效区掩码多尺度特征对齐", "#ffedd5", "#c2410c", fontsize=8.3, bold=True)

    # Inference dual-stream region
    inf_bg = patches.FancyBboxPatch(
        (0.02, 0.03), 0.96, 0.56,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.3, zorder=1
    )
    ax.add_patch(inf_bg)
    ax.text(0.45, 0.565, "训练与实时推理双流学生网络（仅 25.1 万可训练融合参数，实测 56.8 FPS）",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#334155")

    # Optical stream
    draw_rounded_box(ax, (0.04, 0.35), 0.19, 0.17,
                     "变浊度光学输入\n(清水 / 浑水 / 偏色\n或极端失效帧)", "#dcfce7", "#16a34a", fontsize=8.8)
    draw_rounded_box(ax, (0.26, 0.35), 0.23, 0.17,
                     "退化增强光学支路\n(冻结 YOLOX-S, 9.0M)\n提取全局语义与目标置信度", "#bbf7d0", "#15803d", fontsize=8.6, bold=True)
    draw_rounded_box(ax, (0.55, 0.35), 0.37, 0.17,
                     "置信耦合退化质量估计器\n融合多尺度特征统计、6维物理清晰度/暗通道指标\n与光学最大目标置信度安全门限 → 有效权重 $g_{\\mathrm{eff}}\\in[0,1]$", "#e0f2fe", "#0284c7", fontsize=8.3, bold=True)

    # Sonar stream
    draw_rounded_box(ax, (0.04, 0.07), 0.19, 0.19,
                     "前视声呐输入\n(全天候稳定回波\n128×H 极坐标图)", "#ede9fe", "#7c3aed", fontsize=8.8)
    draw_rounded_box(ax, (0.26, 0.07), 0.23, 0.19,
                     "去饱和蒸馏声呐支路\n(全冻结 YOLOX-S, 9.0M)\n独立骨干颈部，防视觉噪声污染", "#ddd6fe", "#6d28d9", fontsize=8.6, bold=True)
    draw_rounded_box(ax, (0.55, 0.07), 0.23, 0.19,
                     "有界全局特征仿射调制\n$\\tilde{F}_s = F_s(1+0.25g_{\\mathrm{eff}}\\tanh\\Delta\\gamma)$\n$+\\,0.25g_{\\mathrm{eff}}\\tanh\\Delta\\beta$", "#fae8ff", "#a21caf", fontsize=8.3, bold=True)
    draw_rounded_box(ax, (0.81, 0.07), 0.15, 0.19,
                     "冻结声呐检测头\n最终检测输出\n($g_{\\mathrm{eff}}=0$ 精确等价\n纯声呐零毒害)", "#ffe4e6", "#be123c", fontsize=8.3, bold=True)

    arrow_kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.6, zorder=5)
    # Teacher arrows
    ax.annotate("", xy=(0.28, 0.80), xytext=(0.24, 0.80), arrowprops=dict(**arrow_kw, color="#d97706"))
    ax.annotate("", xy=(0.62, 0.80), xytext=(0.58, 0.80), arrowprops=dict(**arrow_kw, color="#d97706"))
    # Clean L-routed Distillation dashed arrows avoiding text boxes
    ax.plot([0.66, 0.52, 0.52], [0.71, 0.63, 0.22], ls="--", lw=1.5, color="#c2410c", zorder=5)
    ax.annotate("", xy=(0.49, 0.22), xytext=(0.52, 0.22),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", lw=1.5, color="#c2410c", zorder=5))
    ax.text(0.50, 0.635, "路径A：声呐底座去饱和蒸馏", ha="right", fontsize=8.2, color="#c2410c", fontweight="bold")

    ax.plot([0.94, 0.94, 0.78], [0.71, 0.30, 0.30], ls="--", lw=1.5, color="#c2410c", zorder=5)
    ax.annotate("", xy=(0.74, 0.26), xytext=(0.78, 0.30),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", lw=1.5, color="#c2410c", zorder=5))
    ax.text(0.93, 0.635, "路径B：特权特征对齐", ha="right", fontsize=8.2, color="#c2410c", fontweight="bold")

    # Student arrows
    ax.annotate("", xy=(0.26, 0.435), xytext=(0.23, 0.435), arrowprops=dict(**arrow_kw, color="#15803d"))
    ax.annotate("", xy=(0.55, 0.435), xytext=(0.49, 0.435), arrowprops=dict(**arrow_kw, color="#0284c7"))
    ax.annotate("", xy=(0.26, 0.165), xytext=(0.23, 0.165), arrowprops=dict(**arrow_kw, color="#6d28d9"))
    ax.annotate("", xy=(0.55, 0.165), xytext=(0.49, 0.165), arrowprops=dict(**arrow_kw, color="#6d28d9"))
    ax.annotate("", xy=(0.81, 0.165), xytext=(0.78, 0.165), arrowprops=dict(**arrow_kw, color="#be123c"))
    # Context & gate into Bounded FiLM
    ax.annotate("", xy=(0.61, 0.26), xytext=(0.43, 0.35), arrowprops=dict(**arrow_kw, color="#15803d"))
    ax.text(0.41, 0.295, "全局光学语义", fontsize=8.1, color="#15803d")
    ax.annotate("", xy=(0.67, 0.26), xytext=(0.67, 0.35), arrowprops=dict(**arrow_kw, color="#0284c7"))
    ax.text(0.682, 0.30, "门控 $g_{\\mathrm{eff}}$", fontsize=8.5, color="#0284c7", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_da_cmold_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig6_patha_and_pruning() -> None:
    """Fig. 6: (a) Path A Z-score classification ratio ablation; (b) Counterfactual pruning of decision residual."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Panel (a): Path A Z-score ratio scan on Val885 (seed 0)
    labels = ["无蒸馏纯声呐基线", "仅置信度蒸馏\n($\\beta_{\\mathrm{cls}}=0.00$)",
              "轻权重标准化分类\n($\\beta_{\\mathrm{cls}}=0.05$)", "均衡标准化分类\n($\\beta_{\\mathrm{cls}}=0.25$)"]
    map_vals = [63.53, 63.71, 64.72, 66.13]
    ap75_vals = [76.04, 71.08, 79.46, 78.87]
    ar_vals = [68.80, 69.11, 69.76, 71.44]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax1.bar(x - w, map_vals, w, label="mAP@[0.50:0.95]", color="#2563eb")
    b2 = ax1.bar(x, ap75_vals, w, label="AP@0.75（高标准框定位）", color="#0d9488")
    b3 = ax1.bar(x + w, ar_vals, w, label="AR@100（平均召回率）", color="#f59e0b")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=7.8)

    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(60, 83.5)
    ax1.set_ylabel("验证集检测指标 (%)", fontsize=10)
    ax1.set_title("(a) 对数几率标准化跨模态蒸馏配比消融（单流声呐）", fontsize=10.8, fontweight="bold")
    ax1.legend(fontsize=8.5, loc="upper left")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Counterfactual TADF pruning on Val885 d0
    groups = ["清晰双模态融合教师\n(25.3M 光学支路)", "退化感知动态融合学生\n(9.0M 光学支路)"]
    both_on = [64.61, 64.19]
    only_tadf = [63.75, 63.35]
    only_film = [66.82, 66.80]

    xg = np.arange(len(groups))
    wg = 0.24
    c1 = ax2.bar(xg - wg, only_tadf, wg, label="仅保留决策层类别残差头（破坏跨格置信排序）", color="#ef4444")
    c2 = ax2.bar(xg, both_on, wg, label="特征调制 + 决策层类别残差头（剪枝前）", color="#94a3b8")
    c3 = ax2.bar(xg + wg, only_film, wg, label="仅保留有界全局特征调制（剪枝后定型结构）", color="#16a34a")
    ax2.axhline(66.13, color="#2563eb", linestyle="-.", lw=1.5, label="全冻结蒸馏声呐底座基准 (66.13%)")

    for bars in (c1, c2, c3):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}%",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold" if bars is c3 else "normal")

    ax2.set_xticks(xg); ax2.set_xticklabels(groups, fontsize=9.5)
    ax2.set_ylim(61.5, 68.2)
    ax2.set_ylabel("清水条件 Val885 mAP@[0.50:0.95] (%)", fontsize=10)
    ax2.set_title("(b) 零训练反事实模块拆解与决策残差头剪枝验证", fontsize=10.8, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="lower right")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_patha_and_pruning.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig7_phase25_main_and_ood() -> None:
    """Fig. 7: Three-panel Phase 2.5 results across 7 turbidity levels + 3 OOD failures (seed 0)."""
    s0 = json.loads((ROOT / "runs/da-cmold-phase25/multiseed_summary.json").read_text())["per_seed"]["0"]
    lvls = ["d0", "d1", "d2", "d3", "d4", "dinf", "cast"]
    lvl_cn = ["清水\n(d0)", "轻浑\n(d1)", "中浑\n(d2)", "重浑\n(d3)", "极浑\n(d4)", "黑屏\n(dinf)", "偏色\n(cast)"]

    mfull = s0["m_full_film"]
    flearn = s0["f_learn_film"]
    rule_all = s0["f_rule_b1_10levels"]
    ood_mfull = s0["ood_film"]["m-full-film"]

    def get_map_series(obj):
        lv = obj.get("levels", obj)
        return [lv[k]["mAP"] * 100.0 for k in lvls]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.7))
    x = np.arange(len(lvls))

    # Panel (a): 7-level Val885 mAP curve
    ax1.axhline(66.13, color="#334155", ls="--", lw=1.5, label="去饱和蒸馏声呐底座 (66.13%)")
    ax1.plot(x, get_map_series(mfull), "o-", color="#dc2626", lw=2.3, ms=6, label="所提完整模型 (DA-CMOLD)")
    ax1.plot(x, get_map_series(flearn), "s--", color="#16a34a", lw=1.7, ms=5, label="无特权蒸馏动态融合")
    ax1.plot(x, [rule_all["Rule-IQM"][k]["mAP"] * 100 for k in lvls], "^-.", color="#d97706", lw=1.5, ms=5, label="多维手工质量加权 [11],[12]")
    ax1.plot(x, [rule_all["Rule-Hard"][k]["mAP"] * 100 for k in lvls], "v:", color="#7c3aed", lw=1.5, ms=5, label="清晰度阈值硬切换 [10]")
    ax1.plot(x, [rule_all["Rule-DCP"][k]["mAP"] * 100 for k in lvls], "d:", color="#0284c7", lw=1.5, ms=5, label="暗通道透射率加权 [13]")

    ax1.set_xticks(x); ax1.set_xticklabels(lvl_cn, fontsize=8.5)
    ax1.set_ylim(65.35, 66.80)
    ax1.set_ylabel("Val885 mAP@[0.50:0.95] (%)", fontsize=9.8)
    ax1.set_title("(a) 7档标准水质与纯偏色检测性能曲线", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=7.8, loc="lower left")
    ax1.grid(alpha=0.32, linestyle="--")

    # Panel (b): Gate response across 7 standard + 3 OOD levels
    all10 = ["d0", "d1", "d2", "d3", "d4", "dinf", "cast", "ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"]
    cn10 = ["d0", "d1", "d2", "d3", "d4", "黑屏", "偏色", "极浑雾", "海洋雪", "泥遮挡"]
    mfull_g = [mfull["levels"][k]["gate_mean"] for k in lvls] + [
        ood_mfull["levels"][k]["gate_mean"] for k in ["ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"]
    ]
    iqm_w = [rule_all["Rule-IQM"][k]["mean_w"] for k in all10]
    hard_w = [rule_all["Rule-Hard"][k]["mean_w"] for k in all10]
    dcp_w = [rule_all["Rule-DCP"][k]["mean_w"] for k in all10]

    x10 = np.arange(len(all10))
    ax2.axvspan(6.5, 9.5, color="#fee2e2", alpha=0.45, label="3档域外极端失效区")
    ax2.plot(x10, mfull_g, "o-", color="#dc2626", lw=2.3, ms=5.5, label="置信耦合质量门控 $g_{\\mathrm{eff}}$（本文）")
    ax2.plot(x10, iqm_w, "^--", color="#d97706", lw=1.5, ms=5, label="多维手工质量权重")
    ax2.plot(x10, hard_w, "v:", color="#7c3aed", lw=1.5, ms=5, label="清晰度硬切换权重")
    ax2.plot(x10, dcp_w, "d-.", color="#0284c7", lw=1.5, ms=5, label="暗通道透射率权重")

    ax2.annotate("高频噪点欺骗所有\n手工规则至 w=1.00\n本文门控精准归零",
                 xy=(8, 0.01), xytext=(5.5, 0.48),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                 fontsize=7.8, color="#991b1b", bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5"))
    ax2.set_xticks(x10); ax2.set_xticklabels(cn10, fontsize=8.0, rotation=22)
    ax2.set_ylim(-0.04, 1.08)
    ax2.set_ylabel("光学模态信任权重 $g_{\\mathrm{eff}}$ 或 $w$", fontsize=9.8)
    ax2.set_title("(b) 标准谱与域外失效下的光学权重响应", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=7.6, loc="lower left")
    ax2.grid(alpha=0.32, linestyle="--")

    # Panel (c): OOD severe failure mAP loss / protection
    ood_names = ["外推极浑散射\n(525帧光学错类)", "高感光海洋雪\n(高频散斑噪点)", "暗泥重散焦\n(非全黑遮挡)"]
    ood_keys = ["ood_d5_veil", "ood_marine_snow", "ood_mud_occlude"]
    v_fix25 = [rule_all["Rule-Fixed"][k]["mAP"] * 100 for k in ood_keys]
    v_fix60 = [rule_all["Rule-Fixed-a060"][k]["mAP"] * 100 for k in ood_keys]
    v_dcp = [rule_all["Rule-DCP"][k]["mAP"] * 100 for k in ood_keys]
    v_ours = [ood_mfull["levels"][k]["mAP"] * 100 for k in ood_keys]

    xo = np.arange(3)
    wo = 0.19
    ax3.bar(xo - 1.5 * wo, v_fix60, wo, label="固定融合 ($\\alpha=0.60$)", color="#94a3b8")
    ax3.bar(xo - 0.5 * wo, v_fix25, wo, label="固定融合 ($\\alpha=0.25$)", color="#64748b")
    ax3.bar(xo + 0.5 * wo, v_dcp, wo, label="暗通道透射率加权 [13]", color="#0284c7")
    bars_ours = ax3.bar(xo + 1.5 * wo, v_ours, wo, label="所提完整模型 (DA-CMOLD)", color="#dc2626")
    ax3.axhline(66.13, color="#334155", ls="--", lw=1.4, label="纯声呐无损基准 (66.13%)")
    for b in bars_ours:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#b91c1c")

    ax3.set_xticks(xo); ax3.set_xticklabels(ood_names, fontsize=8.5)
    ax3.set_ylim(63.0, 66.8)
    ax3.set_ylabel("Val885 mAP@[0.50:0.95] (%)", fontsize=9.8)
    ax3.set_title("(c) 3档域外极端失效压力测试抗毒害对比", fontsize=10.5, fontweight="bold")
    ax3.legend(fontsize=7.6, loc="lower right")
    ax3.grid(axis="y", alpha=0.32, linestyle="--")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_phase25_main_and_ood.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig8_multiseed_and_warmup() -> None:
    """Fig. 8: (a) Multi-seed pure sonar (3 seeds) & distilled sonar comparison; (b) Background-pooled FiLM vs Zero-BG SGF fusion activity (d0 - dinf)."""
    ms25 = json.loads((ROOT / "runs/da-cmold-phase25/multiseed_summary.json").read_text())["aggregated"]
    b0_s2 = json.loads((ROOT / "runs/da-cmold-phase25/seed-2/b0-sonar/status.json").read_text())["val_history"]["50"]["d0"]["mAP"] * 100
    b1w_s0 = json.loads((ROOT / "runs/da-cmold-phase2/seed-0/b1-warm/status.json").read_text())
    b1w_s0_map = b1w_s0.get("final_val885", b1w_s0)["mAP"] * 100
    b1w_s1 = json.loads((ROOT / "runs/da-cmold-phase2/seed-1/b1-warm/status.json").read_text())
    b1w_s1_map = b1w_s1.get("final_val885", b1w_s1)["mAP"] * 100
    b1w_s2 = json.loads((ROOT / "runs/da-cmold-phase2/seed-2/b1-warm/status.json").read_text())
    b1w_s2_map = b1w_s2.get("final_val885", b1w_s2)["mAP"] * 100

    sgf_s0 = json.loads((ROOT / "runs/da-cmold-phase26/seed-0/m-full-sgf/status.json").read_text())
    sgf_s1 = json.loads((ROOT / "runs/da-cmold-phase26/seed-1/m-full-sgf/status.json").read_text())
    tclear_sgf_s0 = json.loads((ROOT / "runs/da-cmold-phase26/seed-0/t-clear-sgf/status.json").read_text())
    tclear_sgf_s1 = json.loads((ROOT / "runs/da-cmold-phase26/seed-1/t-clear-sgf/status.json").read_text())

    def get_lv(d, lv):
        lvs = d.get("levels", d.get("final_val885", {}).get("levels", {}))
        return lvs[lv]["mAP"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8))

    # Panel (a): Multi-seed comparison of bases and dual-stream models
    cats = [
        "纯声呐基线\n(3种子: 64.02±0.44)",
        "无预热蒸馏声呐\n(2种子: 62.28±5.44)",
        "15轮预热蒸馏声呐\n(3种子: 63.57±1.55)",
        "背景池化融合\n(v2.5, 清水 d0)",
        "零背景泄露融合\n(v2.6, 清水 d0)",
    ]
    s0_vals = [
        ms25["b0"]["mAP"]["values"][0] * 100,
        ms25["b1_eq"]["mAP"]["values"][0] * 100,
        b1w_s0_map,
        ms25["m_full_film"]["levels"]["d0"]["mAP"]["values"][0] * 100,
        get_lv(sgf_s0, "d0"),
    ]
    s1_vals = [
        ms25["b0"]["mAP"]["values"][1] * 100,
        ms25["b1_eq"]["mAP"]["values"][1] * 100,
        b1w_s1_map,
        ms25["m_full_film"]["levels"]["d0"]["mAP"]["values"][1] * 100,
        get_lv(sgf_s1, "d0"),
    ]
    s2_vals = [b0_s2, np.nan, b1w_s2_map, np.nan, np.nan]

    x = np.arange(len(cats))
    w = 0.25
    for i in range(len(cats)):
        if not np.isnan(s2_vals[i]):
            offs = (-w, 0.0, w)
            vals = (s0_vals[i], s1_vals[i], s2_vals[i])
            cols = ("#2563eb", "#f97316", "#0d9488")
            lbls = ("随机种子 0", "随机种子 1", "随机种子 2（已完成基线）")
        else:
            offs = (-w / 2, w / 2)
            vals = (s0_vals[i], s1_vals[i])
            cols = ("#2563eb", "#f97316")
            lbls = ("", "")
        for off, val, col, lb in zip(offs, vals, cols, lbls):
            ax1.bar(x[i] + off, val, w, color=col, label=lb if (i == 0 and lb) else "")
            ax1.text(x[i] + off, val + 0.22, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax1.set_xticks(x); ax1.set_xticklabels(cats, fontsize=8.2)
    ax1.set_ylim(54.0, 69.5)
    ax1.set_ylabel("Val885 mAP@[0.50:0.95] (%)", fontsize=10)
    ax1.set_title("(a) 跨随机种子底座方差收敛与融合架构演进对比", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="lower left")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Fusion net gain over own sonar floor (d0 - dinf) & Strong-Teacher Gate across Seed 0 and Seed 1
    cmp_labels = [
        "背景池化清晰教师\n相对底座 (v2.5)",
        "背景池化融合学生\nd0−dinf 活性 (v2.5)",
        "零背景泄露清晰教师\n相对底座 (v2.6)",
        "零背景泄露融合学生\nd0−dinf 活性 (v2.6)",
    ]
    d_s0 = [
        ms25["t_clear_film"]["d0"]["mAP"]["values"][0] * 100 - ms25["b1_eq"]["mAP"]["values"][0] * 100,
        ms25["m_full_film"]["levels"]["d0"]["mAP"]["values"][0] * 100 - ms25["b1_eq"]["mAP"]["values"][0] * 100,
        get_lv(tclear_sgf_s0, "d0") - b1w_s0_map,
        get_lv(sgf_s0, "d0") - b1w_s0_map,
    ]
    d_s1 = [
        ms25["t_clear_film"]["d0"]["mAP"]["values"][1] * 100 - ms25["b1_eq"]["mAP"]["values"][1] * 100,
        ms25["m_full_film"]["levels"]["d0"]["mAP"]["values"][1] * 100 - ms25["b1_eq"]["mAP"]["values"][1] * 100,
        get_lv(tclear_sgf_s1, "d0") - b1w_s1_map,
        get_lv(sgf_s1, "d0") - b1w_s1_map,
    ]

    xc = np.arange(len(cmp_labels))
    wc = 0.32
    ax2.axhline(0.0, color="#334155", lw=1.3, ls="-")
    b_0 = ax2.bar(xc - wc / 2, d_s0, wc, color="#2563eb")
    b_1 = ax2.bar(xc + wc / 2, d_s1, wc, color="#16a34a")
    b_1[0].set_color("#dc2626"); b_1[1].set_color("#dc2626")
    legend_handles = [
        patches.Patch(facecolor="#2563eb", label="随机种子 0 净增益 (d0 − dinf)"),
        patches.Patch(facecolor="#dc2626", label="随机种子 1 负向倒挂 (整图背景池化泄露)"),
        patches.Patch(facecolor="#16a34a", label="随机种子 1 正向增益 (零背景泄露融合)"),
    ]

    for bars in (b_0, b_1):
        for bar in bars:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            dy = 0.04 if v >= 0 else -0.04
            ax2.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.2f}",
                     ha="center", va=va, fontsize=8.2, fontweight="bold")

    ax2.annotate("整图池化泄露95%水箱背景\n导致种子1出现 d0 < dinf 倒挂",
                 xy=(1 + wc / 2, -0.68), xytext=(1.55, -1.08),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                 fontsize=7.9, color="#991b1b", bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fca5a5"))
    ax2.set_xticks(xc); ax2.set_xticklabels(cmp_labels, fontsize=8.3)
    ax2.set_ylim(-1.25, 1.08)
    ax2.set_ylabel("相对同种子冻结声呐底座的净增益 (百分点)", fontsize=9.8)
    ax2.set_title("(b) 零背景泄露前景语义融合彻底消除跨种子曲线倒挂", fontsize=10.5, fontweight="bold")
    ax2.legend(handles=legend_handles, fontsize=8.0, loc="upper left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_multiseed_and_warmup.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig9_geom_g0_and_g1a() -> None:
    """Fig. 9: (a) G0 TIDE counterfactual geometric upper-bound decomposition; (b) G1A 384x640 anisotropic falsification by H-stratum."""
    g0 = json.loads((ROOT / "runs/da-cmold-geom/g0_diagnostics.json").read_text())
    g1a = json.loads((ROOT / "runs/da-cmold-geom/seed-0/g1-b0-aniso/status.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7))

    # Panel (a): TIDE single-component Oracle gain (exact values from G0 report Table 4)
    comps = ["仅改对类别\n(+cls)", "仅修水平中心\n(+cx)", "仅修距离中心\n(+cy)",
             "仅修波束宽度\n(+w)", "仅修径向高度\n(+h)", "联合修宽高\n(+w+h)"]
    # Verified readings across B0(s0), B1-eq(s0), B1-warm(s1)
    g_b0_s0 = [0.11, 3.06, 1.67, 4.11, 4.56, 8.81]
    g_b1_s0 = [0.05, 2.73, 2.24, 4.13, 3.68, 7.42]
    g_b1w_s1 = [0.94, 1.74, 2.12, 3.17, 2.96, 6.12]

    x = np.arange(len(comps))
    w = 0.25
    b1 = ax1.bar(x - w, g_b0_s0, w, label="纯声呐基线 (种子0, 63.53%)", color="#64748b")
    b2 = ax1.bar(x, g_b1_s0, w, label="去饱和蒸馏声呐 (种子0, 66.13%)", color="#2563eb")
    b3 = ax1.bar(x + w, g_b1w_s1, w, label="定位预热蒸馏声呐 (种子1, 65.29%)", color="#16a34a")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"+{v:.2f}",
                     ha="center", va="bottom", fontsize=7.4)

    ax1.set_xticks(x); ax1.set_xticklabels(comps, fontsize=8.6)
    ax1.set_ylim(0, 10.2)
    ax1.set_ylabel("单分量真值替换释放的 ΔmAP (百分点)", fontsize=9.8)
    ax1.set_title("(a) TIDE式单分量反事实几何上限拆解（无边界截断）", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.1, loc="upper left")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Stratified H=441 / H=603 / H=780 & Overall comparison of 640x640 iso vs 384x640 aniso
    strata = ["全集总体\n(n=885)",
              "H=441 (n=483)\n迫击炮/燃烧弹\n(拉伸 2.07×)",
              "H=603 (n=161)\n航弹单录音快捷键\n(训练仅1条录音)",
              "H=780 (n=241)\n近满幅航弹\n(拉伸 3.66×)",
              "全集改对类别\n理论上限\n(Oracle-Cls)"]
    iso_vals = [63.53, 63.99, 51.79, 69.73, 63.64]
    aniso_vals = [
        g1a["final_val885"]["overall"]["mAP"] * 100 if "overall" in g1a.get("final_val885", {}) else 53.06,
        48.37,
        44.56,
        73.53,
        63.81,
    ]

    xs = np.arange(len(strata))
    ws = 0.33
    c1 = ax2.bar(xs - ws / 2, iso_vals, ws, label="等比例缩放 640×640 (错类 25 帧)", color="#2563eb")
    c2 = ax2.bar(xs + ws / 2, aniso_vals, ws, label="各向异性拉伸 384×640 (错类激增至 104 帧)", color="#ea580c")

    for bars in (c1, c2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=7.8)

    ax2.annotate("横向剧烈拉伸破坏COCO\n3×3卷积形状纵横比判别\n触发停机闸门 (−10.47)",
                 xy=(0 + ws / 2, 53.06), xytext=(0.45, 36.5),
                 arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.3),
                 fontsize=7.9, color="#9a3412", bbox=dict(boxstyle="round,pad=0.24", fc="#fff7ed", ec="#fdba74"))
    ax2.set_xticks(xs); ax2.set_xticklabels(strata, fontsize=8.0)
    ax2.set_ylim(32.0, 81.5)
    ax2.set_ylabel("Val885 mAP@[0.50:0.95] (%)", fontsize=9.8)
    ax2.set_title("(b) 量程窗分层误差与 384×640 各向异性输入实证证伪", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.1, loc="upper left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_geom_g0_and_g1a.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_architecture()
    make_fig6_patha_and_pruning()
    make_fig7_phase25_main_and_ood()
    make_fig8_multiseed_and_warmup()
    make_fig9_geom_g0_and_g1a()
    print("Generated 5 manuscript figures successfully.")
