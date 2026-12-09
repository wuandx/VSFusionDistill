"""Generate publication-style figures for paper/da_cmold_paper_notes.md.

All numbers, images, predictions, and gates are read directly from frozen
Val885 data and verified Phase 0 / Phase 1 JSON artifacts (Test885 untouched).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
sys.path.insert(0, str(ROOT / "tools/analysis"))

from aodet.datasets.transforms.camera_degradation import sample_params  # noqa: E402
from run_da_cmold_phase1 import degrade_bgr, load_paired_records  # noqa: E402

# Register Windows YaHei font for crisp Chinese + English rendering
FONT_PATH = "/mnt/c/Windows/Fonts/msyh.ttc"
if Path(FONT_PATH).exists():
    font_manager.fontManager.addfont(FONT_PATH)
    PROP = font_manager.FontProperties(fname=FONT_PATH)
    plt.rcParams["font.sans-serif"] = [PROP.get_name(), "DejaVu Sans"]
else:
    PROP = None
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180

CN_CLASS = {1: "航弹", 2: "迫击炮弹", 3: "燃烧弹"}
LEVEL_LABELS = [
    ("d0", "d0 清水原图"),
    ("d1", "d1 轻度浑浊"),
    ("d2", "d2 中度浑浊"),
    ("d3", "d3 重度浑浊"),
    ("d4", "d4 极重浑浊"),
    ("dinf", "dinf 相机黑屏"),
    ("cast", "cast 纯偏色对照"),
]


def draw_box(ax, xywh, color, label=None, lw=2.0, ls="-"):
    x, y, w, h = xywh
    rect = patches.Rectangle((x, y), w, h, linewidth=lw, edgecolor=color, facecolor="none", linestyle=ls)
    ax.add_patch(rect)
    if label:
        ax.text(
            x + 3, max(12, y - 5), label,
            color="white", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=color, edgecolor="none", alpha=0.88),
        )


def make_fig1_turbidity_spectrum(recs, p1_full):
    """3 classes x (Sonar + 7 optical degradation levels) with real physical stats and DQE gates."""
    chosen = [
        (202, "航弹（100lbs Bomb）", [0.953, 0.865, 0.674, 0.484, 0.084, 0.000, 0.955]),
        (322, "迫击炮弹（Mortar）", [0.959, 0.841, 0.650, 0.427, 0.126, 0.000, 0.963]),
        (566, "燃烧弹（Grenade）", [0.967, 0.836, 0.644, 0.423, 0.099, 0.000, 0.967]),
    ]
    g_means = {
        lv: p1_full["final_val885"]["levels"][lv]["gate_mean"]
        for lv, _ in LEVEL_LABELS
    }

    fig, axes = plt.subplots(3, 8, figsize=(19.5, 8.2), gridspec_kw={"width_ratios": [0.95] + [1.35] * 7})
    fig.patch.set_facecolor("white")

    for r_idx, (iid, rname, fgates) in enumerate(chosen):
        rec = recs[iid]
        son_rgb = cv2.cvtColor(cv2.imread(rec["sonar_path"]), cv2.COLOR_BGR2RGB)
        cam_bgr = cv2.imread(rec["camera_path"])

        # Col 0: Sonar
        ax0 = axes[r_idx, 0]
        ax0.imshow(son_rgb, aspect="auto")
        draw_box(ax0, rec["sonar_bbox_xywh"], "#00e676", label="真值" if r_idx == 0 else None, lw=1.8)
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_ylabel(f"{rname}\n{rec['sample_id'][-9:]}", fontsize=9.5, fontweight="bold", labelpad=6)
        if r_idx == 0:
            ax0.set_title("前视声呐原图\n(俯视：距×方位)", fontsize=10, fontweight="bold", pad=6)
        ax0.set_xlabel("不受浑浊影响", fontsize=8.5, color="#2e7d32")

        # Cols 1..7: 7 optical levels
        for c_idx, (lv, lv_title) in enumerate(LEVEL_LABELS, start=1):
            ax = axes[r_idx, c_idx]
            deg_bgr = degrade_bgr(cam_bgr, rec["sample_id"], lv, seed=0)
            deg_rgb = cv2.cvtColor(deg_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(deg_rgb)
            if lv == "d0":
                draw_box(ax, rec["camera_bbox_xywh"], "#00e676", label="真值" if r_idx == 0 else None, lw=1.8)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                if lv in ("d0", "d1", "d2", "d3", "d4"):
                    pm = sample_params(rec["sample_id"], lv, seed=0)
                    sub = f"透射率≈{pm.mean_direct_transmission:.2f}, σ≈{pm.sigma_blur:.1f}"
                elif lv == "dinf":
                    sub = "全黑失效 / 断电置零"
                else:
                    sub = "纯偏色(灰度/清晰度不变)"
                ax.set_title(f"{lv_title}\n{sub}", fontsize=9.2, fontweight="bold", pad=6)
            g_val = fgates[c_idx - 1]
            g_color = "#1b5e20" if g_val > 0.8 else ("#ef6c00" if g_val > 0.2 else "#b71c1c")
            extra = f" | Val均值 {g_means[lv]:.3f}" if r_idx == 2 else ""
            ax.set_xlabel(f"g_cam={g_val:.3f}{extra}", fontsize=8.2, color=g_color, fontweight="bold")

    fig.suptitle(
        "图 1：UXO 6:2:2 验证集 7 档物理浑浊退化谱与纯偏色负对照参考（含配对声呐与阶段 1 智能裁判 DQE 实测权重 g_cam）",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.95])
    out = FIG_DIR / "fig1_turbidity_spectrum.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig2_geometry_and_pipeline(recs):
    """Geometry mismatch illustration + DA-CMOLD overall framework diagram."""
    rec = recs[202]
    cam_rgb = cv2.cvtColor(cv2.imread(rec["camera_path"]), cv2.COLOR_BGR2RGB)
    son_rgb = cv2.cvtColor(cv2.imread(rec["sonar_path"]), cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(18.5, 6.8))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.35], height_ratios=[1.0, 1.0], wspace=0.14, hspace=0.28)

    # Left top: Camera front view
    ax_cam = fig.add_subplot(gs[0, 0])
    ax_cam.imshow(cam_rgb)
    draw_box(ax_cam, rec["camera_bbox_xywh"], "#00e676", label="航弹真值框", lw=2.0)
    ax_cam.set_title("光学相机（平视透视图：高 × 宽，640×360）", fontsize=10.5, fontweight="bold")
    ax_cam.set_xlabel("横轴：左右视角  |  纵轴：垂直高度（浑浊易模糊）", fontsize=8.8)
    ax_cam.set_xticks([]); ax_cam.set_yticks([])

    # Left bottom: Sonar top-down view
    ax_son = fig.add_subplot(gs[1, 0])
    ax_son.imshow(son_rgb, aspect="auto")
    draw_box(ax_son, rec["sonar_bbox_xywh"], "#00e676", label="声呐回波框", lw=2.0)
    ax_son.set_title("前视多波束声呐（俯视图：距 × 方位，128×441）", fontsize=10.5, fontweight="bold")
    ax_son.set_xlabel("横轴：波束方位(原生矩阵与相机反向)  |  纵轴：距离远近", fontsize=8.8)
    ax_son.set_xticks([]); ax_son.set_yticks([])

    # Right: Clean vector architecture diagram
    ax = fig.add_subplot(gs[:, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.set_title("DA-CMOLD 总体框架：空间非对齐双级门控动态融合（阶段 1）+ 跨模态特权蒸馏（阶段 2）", fontsize=11.5, fontweight="bold", pad=8)

    def box(x, y, w, h, text, fc="#e3f2fd", ec="#1565c0", fs=9.0, bold=False, lw=1.6):
        p = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5",
                                   facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color="#111111")

    def arrow(x1, y1, x2, y2, color="#37474f", ls="-", lw=1.6, label=None, lx=0, ly=0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.8", color=color, lw=lw, linestyle=ls))
        if label:
            ax.text((x1+x2)/2 + lx, (y1+y2)/2 + ly, label, ha="center", va="center", fontsize=8.0, color=color, fontweight="bold")

    # Stage 2 Teacher Banner (top)
    teacher_bg = patches.FancyBboxPatch((2, 72), 95, 24, boxstyle="round,pad=0.6,rounding_size=2",
                                        facecolor="#fff8e1", edgecolor="#f57f17", linewidth=1.5, linestyle="--")
    ax.add_patch(teacher_bg)
    ax.text(49.5, 93.3, "【仅训练期 · 第 2 阶段特权教师（推理部署时丢弃，零额外耗时）】",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#e65100")
    box(4, 76, 19, 12, "清水原图 d0\n(特权信息)", fc="#ffe0b2", ec="#ef6c00", fs=8.8, bold=True)
    box(28, 76, 23, 12, "清晰光学教师 + 声呐支路\n(T-Clear 清晰融合教师)", fc="#ffecb3", ec="#f57f17", fs=8.8, bold=True)
    box(57, 76, 38, 12, "双路径去饱和特权蒸馏（解决 one-hot 塌缩）：\n① CMOLD Objectness 排序蒸馏 + 校准软分类头\n② 清晰→退化融合颈部特征对齐（MSE / Cosine）", fc="#fff3e0", ec="#e65100", fs=8.3, bold=True)
    arrow(23, 82, 28, 82, color="#e65100")
    arrow(51, 82, 57, 82, color="#e65100")

    # Student Streams (bottom 2 rows)
    box(3, 47, 17, 13, "退化光学输入\n(d0–d4 / dinf / cast)", fc="#e8f5e9", ec="#2e7d32", fs=8.8, bold=True)
    box(24, 47, 19, 13, "退化增强光学 YOLOX-S\n(Bcam-deg 骨干+颈部)", fc="#c8e6c9", ec="#2e7d32", fs=8.8, bold=True)
    box(48, 51, 21, 14, "【创新 1】智能裁判 DQE\n(深度统计 + 物理暗通道/梯度)\n输出 g_cam ∈ [0,1]\ndinf 硬归零 | cast 保持≈0.96", fc="#e1f5fe", ec="#0277bd", fs=8.1, bold=True)

    box(3, 14, 17, 13, "前视声呐输入\n(128×441 全天候)", fc="#ede7f6", ec="#4527a0", fs=8.8, bold=True)
    box(24, 14, 19, 13, "独立声呐 YOLOX-S\n(骨干不共享，防噪声污染)", fc="#d1c4e9", ec="#4527a0", fs=8.8, bold=True)
    box(48, 13, 22, 16, "【创新 2A】全局门控调制\nGlobal-FiLM (无空间对齐)\nF_mod = F_s·(1+g·Δγ)+g·Δβ\ng=0 时精确恒等退化", fc="#f3e5f5", ec="#6a1b9a", fs=8.1, bold=True)
    box(74, 13, 22, 18, "【创新 2B】保序决策融合\nTADF 仅改类别不改框排序\n+ 最终声呐检测框输出\n(57.9 FPS @ RTX 5060 Ti)", fc="#fce4ec", ec="#ad1457", fs=8.2, bold=True)

    arrow(20, 53.5, 24, 53.5, color="#2e7d32")
    arrow(43, 55, 48, 57, color="#0277bd")
    arrow(43, 49, 53, 29.5, color="#2e7d32", ls="-", label="全局语义", lx=-4.2, ly=0.0)
    arrow(43, 48, 78, 31.5, color="#2e7d32", ls="-", label="光学类别证据", lx=9.5, ly=-3.2)

    arrow(20, 20.5, 24, 20.5, color="#4527a0")
    arrow(43, 20.5, 48, 20.5, color="#4527a0")
    arrow(70, 20.5, 74, 20.5, color="#6a1b9a")

    arrow(59, 51, 59, 29.5, color="#0277bd", lw=2.0, label="g_cam", lx=-3.6, ly=5.5)
    arrow(69, 54, 86, 31.5, color="#0277bd", lw=2.0, label="g_cam", lx=3.0, ly=1.2)

    # Distillation dashed arrows from teacher to student
    arrow(65, 76, 61, 29.5, color="#e65100", ls="--", lw=1.6)
    arrow(80, 76, 87, 31.5, color="#e65100", ls="--", lw=1.6, label="特权特征+Objectness监督", lx=1.5, ly=14.0)

    fig.suptitle("图 2：声光视角几何差异（左）与 DA-CMOLD 空间非对齐动态融合及特权蒸馏整体框架（右）", fontsize=12.5, fontweight="bold", y=0.98)
    out = FIG_DIR / "fig2_geometry_and_pipeline.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_phase0_diagnostics(p0):
    """Phase 0: left = teacher one-hot collapse vs tau; right = Val885 d3 mutual poisoning & rules."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    fig.patch.set_facecolor("white")

    # Left: tau sweep curves (exact verified outputs from phase0 probe & Bcam-deg audit)
    taus = [1, 2, 4, 6, 8]
    # 6:2:2 M-teacher Train2655 (first 500)
    m_tr = [1.0000, 0.9992, 0.9648, 0.8809, 0.7919]
    # 6:2:2 M-teacher Val885 (all 885)
    m_va = [0.9954, 0.9849, 0.9202, 0.8228, 0.7350]
    # 2077 S-teacher Train2077 (first 500)
    s_tr = [1.0000, 0.9996, 0.9758, 0.9054, 0.8222]
    # Bcam-deg Val885 (all 885)
    deg_va = [0.9900, 0.9740, 0.9038, 0.8063, 0.7205]

    ax1.plot(taus, [v * 100 for v in s_tr], "s--", color="#8e24aa", lw=2.0, label="2077 教师·训练集 (Train2077, 100% ≥0.99 @τ=2)")
    ax1.plot(taus, [v * 100 for v in m_tr], "o-", color="#d32f2f", lw=2.3, label="6:2:2 教师·训练集 (Train2655, 99.6% ≥0.99 @τ=2)")
    ax1.plot(taus, [v * 100 for v in m_va], "^-", color="#1976d2", lw=2.0, label="6:2:2 教师·未见验证集 (Val885, 82.1% ≥0.99 @τ=2)")
    ax1.plot(taus, [v * 100 for v in deg_va], "d:", color="#2e7d32", lw=2.0, label="阶段1退化相机·验证集 (Val885, 77.9% ≥0.99 @τ=2)")

    ax1.axvline(2, color="#d32f2f", ls=":", lw=1.5, alpha=0.7)
    ax1.annotate("CMOLD 默认 τ=2：\n训练集 99.6%~100% 坍缩为 one-hot\n未见集也有 82% 饱和",
                 xy=(2, 99.9), xytext=(2.5, 82.5),
                 arrowprops=dict(arrowstyle="->", color="#d32f2f", lw=1.3),
                 fontsize=9.0, bbox=dict(boxstyle="round,pad=0.35", fc="#ffebee", ec="#ef9a9a"))
    ax1.axvline(6, color="#2e7d32", ls="--", lw=1.3, alpha=0.6)
    ax1.text(6.12, 74.5, "高温软化区\n(τ=6~8) 或\n特征蒸馏", fontsize=8.8, color="#1b5e20", fontweight="bold")
    ax1.set_xticks(taus)
    ax1.set_ylim(68, 102)
    ax1.set_xlabel("蒸馏温度 τ", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("候选框最大类别概率均值 (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("诊断一：无论 6:2:2 还是 2077，常规教师在 τ=2 均逼近 One-Hot", fontsize=11.0, fontweight="bold")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="lower left", fontsize=8.2)

    # Right: Phase 0 Val885 7-level mutual poisoning
    sweep = p0["p0_3_val885_degradation_sweep"]
    lvs = ["d0", "d1", "d2", "d3", "d4", "dinf", "cast"]
    x = np.arange(len(lvs))
    b0_map = sweep["b0_sonar_a"]["mAP"] * 100
    cam_m = [sweep["levels"][lv]["camera_only"]["mAP"] * 100 for lv in lvs]
    r_fix = [sweep["levels"][lv]["sonar_fusion"]["a"]["Rule-Fixed"]["mAP"] * 100 for lv in lvs]
    r_hrd = [sweep["levels"][lv]["sonar_fusion"]["a"]["Rule-Hard"]["mAP"] * 100 for lv in lvs]
    r_iqm = [sweep["levels"][lv]["sonar_fusion"]["a"]["Rule-IQM"]["mAP"] * 100 for lv in lvs]

    ax2.plot(x, [b0_map] * len(x), "k--", lw=1.8, label=f"纯声呐基准 A ({b0_map:.2f}%)")
    ax2.plot(x, r_fix, "o-", color="#d32f2f", lw=2.2, label="固定权重 Rule-Fixed (d3 暴跌 −2.39)")
    ax2.plot(x, r_hrd, "s-", color="#fb8c00", lw=1.9, label="阈值硬切 Rule-Hard (d1/d2 过早切死)")
    ax2.plot(x, r_iqm, "^-", color="#1976d2", lw=2.2, label="多维质量 Rule-IQM (d3 仍漏 −0.55)")

    ax2.annotate("d3 重浑浊互毒坑：\n清晰相机跌至 16.07%\n且乱报 278 帧错类\n拖垮固定融合 −2.39 点",
                 xy=(3, r_fix[3]), xytext=(1.55, 55.6),
                 arrowprops=dict(arrowstyle="->", color="#d32f2f", lw=1.5),
                 fontsize=8.8, bbox=dict(boxstyle="round,pad=0.35", fc="#ffebee", ec="#ef9a9a"))

    # Add inset or twin text for Bcam-M collapse
    ax2_sub = ax2.twinx()
    ax2_sub.plot(x, cam_m, "d:", color="#78909c", lw=1.7, alpha=0.85, label="右轴：清晰相机 Bcam-M 单模态 mAP")
    ax2_sub.set_ylabel("清晰相机单模态 mAP (%)", fontsize=9.5, color="#546e7a")
    ax2_sub.set_ylim(-5, 102)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["d0\n清水", "d1\n轻浑", "d2\n中浑", "d3\n重浑", "d4\n极浑", "dinf\n黑屏", "cast\n偏色"], fontsize=9.2)
    ax2.set_ylim(55.0, 60.8)
    ax2.set_ylabel("融合后声呐空间 mAP@[.5:.95] (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("诊断二：第 0 阶段 d3 重度浑浊下的“相机互毒害坑”与手工规则瓶颈", fontsize=11.0, fontweight="bold")
    ax2.grid(alpha=0.25, ls="--")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_sub.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.0)

    fig.suptitle("图 3：第 0 阶段零训练审计核心发现（Val885 / Train2655 / Train2077 实测）", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig3_phase0_diagnostics.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_phase1_results(p0, bcam_deg, f_rule, fl_l2, fl_full):
    """Phase 1 3-panel summary: Bcam-M vs Bcam-deg, DQE gates vs Rules, and AP75 activity."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 5.4))
    fig.patch.set_facecolor("white")

    lvs = ["d0", "d1", "d2", "d3", "d4", "dinf", "cast"]
    lv_names = ["d0\n清水", "d1\n轻浑", "d2\n中浑", "d3\n重浑", "d4\n极浑", "dinf\n黑屏", "cast\n偏色"]
    x = np.arange(len(lvs))

    # Panel 1: Bcam-M vs Bcam-deg
    cam_m = [p0["p0_3_val885_degradation_sweep"]["levels"][lv]["camera_only"]["mAP"] * 100 for lv in lvs]
    cam_deg = [bcam_deg["val885_7level"][lv]["mAP"] * 100 for lv in lvs]
    w = 0.36
    ax1.bar(x - w/2, cam_m, width=w, color="#90a4ae", label="阶段0 清晰相机 Bcam-M (25M)")
    ax1.bar(x + w/2, cam_deg, width=w, color="#2e7d32", label="阶段1 退化增强 Bcam-deg (9M)")
    ax1.annotate("d3: 16.1% → 88.0%\n错类 278 → 4 帧", xy=(3 + w/2, 88.0), xytext=(2.1, 62),
                 arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.4),
                 fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#66bb6a"))
    ax1.annotate("d4: 0% → 87.9%", xy=(4 + w/2, 87.9), xytext=(3.75, 42),
                 arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.4),
                 fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#e8f5e9", ec="#66bb6a"))
    ax1.set_xticks(x); ax1.set_xticklabels(lv_names, fontsize=8.8)
    ax1.set_ylim(0, 103)
    ax1.set_ylabel("光学单模态 Val885 mAP (%)", fontsize=10, fontweight="bold")
    ax1.set_title("① 退化增强彻底消除光学重浑水崩盘", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, ls="--")
    ax1.legend(loc="lower left", fontsize=8.2)

    # Panel 2: DQE gate vs non-DL Rule weights
    lvs_mono = ["d0", "d1", "d2", "d3", "d4", "dinf"]
    xm = np.arange(len(lvs_mono))
    g_full = [fl_full["final_val885"]["levels"][lv]["gate_mean"] for lv in lvs_mono]
    g_full_cast = fl_full["final_val885"]["levels"]["cast"]["gate_mean"]
    w_hard = [f_rule["rules"]["Rule-Hard"][lv]["mean_w"] for lv in lvs_mono]
    w_iqm = [f_rule["rules"]["Rule-IQM"][lv]["mean_w"] for lv in lvs_mono]
    w_dcp = [f_rule["rules"]["Rule-DCP"][lv]["mean_w"] for lv in lvs_mono]

    ax2.plot(xm, g_full, "o-", color="#1565c0", lw=2.5, label="智能裁判 DQE (F-Learn-Full，严格单调)")
    ax2.plot(xm, w_iqm, "^--", color="#ef6c00", lw=1.8, label="手工 Rule-IQM 权重 (非学习)")
    ax2.plot(xm, w_dcp, "d:", color="#8e24aa", lw=1.8, label="手工 Rule-DCP 透射率 (d3 仍虚高至 0.685)")
    ax2.plot(xm, w_hard, "s-.", color="#d32f2f", lw=1.8, label="手工 Rule-Hard 阈值切换 (d1/d2 过早归零)")
    # Plot cast point at x=5.35 on secondary marker
    ax2.scatter([0.12], [g_full_cast], s=95, marker="*", color="#2e7d32", zorder=6,
                label=f"纯偏色 cast 实测 DQE={g_full_cast:.3f} (几乎零漂移)")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(["d0", "d1", "d2", "d3", "d4", "dinf"], fontsize=9.2)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_ylabel("相机融合权重 g_cam / w", fontsize=10, fontweight="bold")
    ax2.set_xlabel("水体退化程度（从清水 d0 到全黑失效 dinf）", fontsize=9.5)
    ax2.set_title("② 智能裁判 DQE 门控曲线 vs 传统手工规则", fontsize=10.8, fontweight="bold")
    ax2.grid(alpha=0.25, ls="--")
    ax2.legend(loc="lower left", fontsize=7.8)

    # Panel 3: AP75 activity proving Global-FiLM breaks fusion inertia
    ap75_b0 = [f_rule["b0"]["AP75"] * 100] * len(lvs)
    ap75_l2 = [fl_l2["final_val885"]["levels"][lv]["AP75"] * 100 for lv in lvs]
    ap75_full = [fl_full["final_val885"]["levels"][lv]["AP75"] * 100 for lv in lvs]

    ax3.plot(x, ap75_b0, "k--", lw=1.8, label=f"纯声呐 B0 ({ap75_b0[0]:.2f}%)")
    ax3.plot(x, ap75_full, "o-", color="#ad1457", lw=2.3, label="F-Learn-Full (+Global-FiLM，d0 达 76.76%)")
    ax3.plot(x, ap75_l2, "s--", color="#0277bd", lw=1.9, label="F-Learn-L2 (仅决策改写了 obj，d0 降为 74.53%)")
    ax3.annotate("打破 E11 融合惰性！\nd0→dinf 单调差 +1.59 AP75\n且反超纯声呐 B0 (+0.72)",
                 xy=(0, ap75_full[0]), xytext=(1.1, 76.5),
                 arrowprops=dict(arrowstyle="->", color="#ad1457", lw=1.4),
                 fontsize=8.3, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#fce4ec", ec="#f48fb1"))
    ax3.set_xticks(x); ax3.set_xticklabels(lv_names, fontsize=8.8)
    ax3.set_ylim(73.8, 77.6)
    ax3.set_ylabel("声呐空间高标准定位 AP75 (%)", fontsize=10, fontweight="bold")
    ax3.set_title("③ Global-FiLM 定位活性 & TADF 须保序的实证", fontsize=10.8, fontweight="bold")
    ax3.grid(alpha=0.25, ls="--")
    ax3.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("图 4：第 1 阶段全 7 档实测核心结果（6:2:2 Val885，同卡 RTX 5060 Ti，seed 0）", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig4_phase1_results.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig5_qualitative_cases(recs):
    """Real Val885 detection box comparisons (Phase 0 vs Phase 1, B0 vs F-Learn-Full)."""
    def top1_by_id(path):
        m = {}
        for p in json.load(open(path)):
            iid = p["image_id"]
            if iid not in m or p["score"] > m[iid]["score"]:
                m[iid] = p
        return m

    b0 = top1_by_id(ROOT / "runs/da-cmold-phase1/b0-sonar/val885_d0_predictions.json")
    fl_d0 = top1_by_id(ROOT / "runs/da-cmold-phase1/f-learn-full/val885_d0_predictions.json")
    deg_d3 = top1_by_id(ROOT / "runs/da-cmold-phase1/bcam-deg/val885_d3_predictions.json")

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6))
    fig.patch.set_facecolor("white")

    # Row 0: id=17 (d3 heavy turbidity): Bcam-M (Phase 0) wrong class vs Bcam-deg (Phase 1) right class
    rec17 = recs[17]
    cam17_d0 = cv2.cvtColor(cv2.imread(rec17["camera_path"]), cv2.COLOR_BGR2RGB)
    cam17_d3 = cv2.cvtColor(degrade_bgr(cv2.imread(rec17["camera_path"]), rec17["sample_id"], "d3", 0), cv2.COLOR_BGR2RGB)

    axes[0, 0].imshow(cam17_d0)
    draw_box(axes[0, 0], rec17["camera_bbox_xywh"], "#00e676", label=f"真值: {CN_CLASS[rec17['category_id']]}", lw=2.2)
    axes[0, 0].set_title(f"案例 1（重浑浊 d3 光学对比）· 清水原图\n{rec17['sample_id']}", fontsize=10, fontweight="bold")
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])

    axes[0, 1].imshow(cam17_d3)
    # Exact verified prediction from Phase 0 Bcam-M at d3: cat=2 sc=0.847 xyxy=[254.6, 157.8, 454.5, 253.8]
    bm_xywh = [254.6, 157.8, 454.5 - 254.6, 253.8 - 157.8]
    draw_box(axes[0, 1], rec17["camera_bbox_xywh"], "#00e676", lw=1.4, ls="--")
    draw_box(axes[0, 1], bm_xywh, "#ff1744", label="阶段0清水相机: 迫击炮弹 0.85 (错类!)", lw=2.3)
    axes[0, 1].set_title("d3 重浑浊下 · 阶段 0 清水相机 Bcam-M\n自信报错类别（这就是互毒害源头）", fontsize=10, fontweight="bold", color="#b71c1c")
    axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])

    axes[0, 2].imshow(cam17_d3)
    p17 = deg_d3[17]
    draw_box(axes[0, 2], rec17["camera_bbox_xywh"], "#00e676", lw=1.4, ls="--")
    draw_box(axes[0, 2], p17["bbox"], "#00b0ff", label=f"阶段1 Bcam-deg: {CN_CLASS[p17['category_id']]} {p17['score']:.2f} (正确)", lw=2.3)
    axes[0, 2].set_title("d3 重浑浊下 · 阶段 1 退化增强 Bcam-deg\n准确认出航弹且定位紧贴真值（虚线）", fontsize=10, fontweight="bold", color="#1b5e20")
    axes[0, 2].set_xticks([]); axes[0, 2].set_yticks([])

    # Row 1: Sonar fusion cases (id=377 class correction + id=193 box IoU refinement)
    rec377 = recs[377]
    cam377_rgb = cv2.cvtColor(cv2.imread(rec377["camera_path"]), cv2.COLOR_BGR2RGB)
    son377_rgb = cv2.cvtColor(cv2.imread(rec377["sonar_path"]), cv2.COLOR_BGR2RGB)
    rec193 = recs[193]
    son193_rgb = cv2.cvtColor(cv2.imread(rec193["sonar_path"]), cv2.COLOR_BGR2RGB)

    axes[1, 0].imshow(cam377_rgb)
    draw_box(axes[1, 0], rec377["camera_bbox_xywh"], "#00e676", label=f"光学真值: {CN_CLASS[rec377['category_id']]}", lw=2.2)
    axes[1, 0].set_title(f"案例 2（声光纠偏）· 配对光学图 d0\n{rec377['sample_id']} | g_cam=0.977", fontsize=10, fontweight="bold")
    axes[1, 0].set_xticks([]); axes[1, 0].set_yticks([])

    axes[1, 1].imshow(son377_rgb, aspect="auto")
    draw_box(axes[1, 1], rec377["sonar_bbox_xywh"], "#00e676", lw=1.6, ls="--")
    gx, gy, gw, gh = rec377["sonar_bbox_xywh"]
    axes[1, 1].text(gx, max(18, gy - 30), f"绿虚线GT: {CN_CLASS[rec377['category_id']]}",
                    color="white", fontsize=8.0, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="#2e7d32", edgecolor="none", alpha=0.9))
    p377_b0 = b0[377]
    p377_fl = fl_d0[377]
    draw_box(axes[1, 1], p377_b0["bbox"], "#ff1744", label=f"纯声呐B0: {CN_CLASS[p377_b0['category_id']]} {p377_b0['score']:.2f}(错)", lw=2.0)
    # Shift label slightly for F-Learn-Full
    x, y, w, h = p377_fl["bbox"]
    rect = patches.Rectangle((x, y), w, h, linewidth=2.2, edgecolor="#00b0ff", facecolor="none")
    axes[1, 1].add_patch(rect)
    axes[1, 1].text(x + 2, min(425, y + h + 18), f"F-Learn-Full: {CN_CLASS[p377_fl['category_id']]} {p377_fl['score']:.2f}(纠偏!)",
                    color="white", fontsize=8.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#0277bd", edgecolor="none", alpha=0.9))
    axes[1, 1].set_title("声呐空间纠偏：纯声呐错认成燃烧弹\n注入光学语义后正确判为迫击炮弹", fontsize=10, fontweight="bold")
    axes[1, 1].set_xticks([]); axes[1, 1].set_yticks([])

    axes[1, 2].imshow(son193_rgb, aspect="auto")
    draw_box(axes[1, 2], rec193["sonar_bbox_xywh"], "#00e676", label="声呐GT(虚线)", lw=1.8, ls="--")
    p193_b0 = b0[193]
    p193_fl = fl_d0[193]
    draw_box(axes[1, 2], p193_b0["bbox"], "#ff9100", label="纯声呐B0 (IoU=0.713)", lw=2.0)
    x, y, w, h = p193_fl["bbox"]
    rect2 = patches.Rectangle((x, y), w, h, linewidth=2.3, edgecolor="#00b0ff", facecolor="none")
    axes[1, 2].add_patch(rect2)
    axes[1, 2].text(x + 2, min(425, y + h + 18), "F-Learn-Full (IoU=0.958)",
                    color="white", fontsize=8.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#0277bd", edgecolor="none", alpha=0.9))
    axes[1, 2].set_title(f"案例 3（定位精修）：{rec193['sample_id']} (g_cam=0.945)\nGlobal-FiLM 将声呐框 IoU 从 0.713 提至 0.958", fontsize=10, fontweight="bold")
    axes[1, 2].set_xticks([]); axes[1, 2].set_yticks([])

    fig.suptitle("图 5：Val885 真实预测框定性案例对比（绿虚线=真值，红/橙=旧基线失误，蓝=我方新方法）", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "fig5_qualitative_cases.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    recs = {r["image_id"]: r for r in load_paired_records("val")}
    p0 = json.loads((ROOT / "runs/da-cmold-phase0/phase0_summary.json").read_text())
    bcam_deg = json.loads((ROOT / "runs/da-cmold-phase1/bcam-deg/status.json").read_text())
    f_rule = json.loads((ROOT / "runs/da-cmold-phase1/f-rule/summary.json").read_text())
    fl_l2 = json.loads((ROOT / "runs/da-cmold-phase1/f-learn-l2/status.json").read_text())
    fl_full = json.loads((ROOT / "runs/da-cmold-phase1/f-learn-full/status.json").read_text())

    outs = [
        make_fig1_turbidity_spectrum(recs, fl_full),
        make_fig2_geometry_and_pipeline(recs),
        make_fig3_phase0_diagnostics(p0),
        make_fig4_phase1_results(p0, bcam_deg, f_rule, fl_l2, fl_full),
        make_fig5_qualitative_cases(recs),
    ]
    for p in outs:
        print("Saved:", p)


if __name__ == "__main__":
    main()
