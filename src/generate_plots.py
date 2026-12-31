"""Generate all 12 publication-grade 300-DPI figures from live CSV/NPZ/JSON outputs."""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from config import CLS_DIR, FIG_DIR, OPT_DIR, PAPER_TOP_MRI_ROIS, PAPER_TOP_PET_ROIS, ROI_NAMES

# Global cohesive academic palette (matching clean Gandhi observation.pdf aesthetic)
NAVY = "#1B365D"
STEEL = "#4A77A5"
SLATE = "#6B8EAD"
TEAL = "#1F7A6E"
GOLD = "#C59224"
CORAL = "#B84A39"
PURPLE = "#6A5ACD"
LIGHT_BG = "#F3F6FA"
GRAY = "#7D8B99"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "axes.edgecolor": "#B8C4D0",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "legend.fontsize": 7.5,
    "figure.facecolor": "white",
})


def _box(ax, x, y, w, h, title, body="", fc="#EEF3F9", ec=NAVY, lw=1.1, tc=NAVY, title_fs=8.0, body_fs=6.6):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                       facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=body_fs, color="#2D3748", linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=tc)


def _arrow(ax, x1, y1, x2, y2, color=NAVY, lw=1.2):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                          color=color, linewidth=lw)
    ax.add_patch(arr)


def plot_fig01_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 11.5), dpi=250)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.968, "Proposed Multimodal AD Detection Framework",
            ha="center", va="center", fontsize=14, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.943, "Base Replication (ILHHO-KELM, Sheng et al. 2024)  vs.  Enhanced Framework (ILHHO-MK-KELM++)",
            ha="center", va="center", fontsize=8.8, color=STEEL, style="italic")

    # Input Layer
    bg1 = FancyBboxPatch((0.03, 0.805), 0.94, 0.115, boxstyle="round,pad=0.006,rounding_size=0.012",
                         facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.0, linestyle="--")
    ax.add_patch(bg1)
    ax.text(0.05, 0.896, "1. MULTIMODAL INPUT & LEAKAGE-FREE PREPROCESSING", fontsize=7.6, fontweight="bold", color=NAVY)
    _box(ax, 0.05, 0.818, 0.21, 0.066, "Structural MRI", "93 GM Volume ROIs\n(Kabani 1998 Atlas)", fc="#E8F0FA", ec=STEEL)
    _box(ax, 0.29, 0.818, 0.21, 0.066, "FDG-PET Imaging", "93 Avg. Intensity ROIs\n(Rigidly Aligned to MRI)", fc="#FDF3E3", ec=GOLD, tc="#7C5808")
    _box(ax, 0.53, 0.818, 0.19, 0.066, "CSF Biomarkers", "3 Assays: Aβ42,\nt-tau, p-tau", fc="#E6F4F1", ec=TEAL, tc=TEAL)
    _box(ax, 0.75, 0.818, 0.20, 0.066, "10-Fold Stratified CV", "Train-only [-1, 1] Scale\n(Zero Data Leakage)", fc="#F1EFFA", ec=PURPLE, tc=PURPLE)
    _arrow(ax, 0.26, 0.851, 0.29, 0.851, STEEL)
    _arrow(ax, 0.50, 0.851, 0.53, 0.851, GOLD)
    _arrow(ax, 0.72, 0.851, 0.75, 0.851, TEAL)

    # Arrows down to two parallel pipelines
    _arrow(ax, 0.30, 0.805, 0.265, 0.768, STEEL, 1.5)
    _arrow(ax, 0.70, 0.805, 0.735, 0.768, TEAL, 1.5)

    # LEFT: Base Paper Pipeline
    bg_l = FancyBboxPatch((0.03, 0.255), 0.45, 0.51, boxstyle="round,pad=0.008,rounding_size=0.015",
                          facecolor="#F6F9FC", edgecolor=STEEL, linewidth=1.3, linestyle="--")
    ax.add_patch(bg_l)
    ax.text(0.255, 0.742, "BASE PAPER: ILHHO-KELM", ha="center", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.text(0.255, 0.721, "(Sheng et al., Comput. Biol. Med. 2024)", ha="center", fontsize=7.0, color=STEEL)

    _box(ax, 0.06, 0.638, 0.39, 0.068, "Naive Feature Concatenation (189-D)",
         "[MRI (93) | PET (93) | CSF (3)] — single flat vector\nNote: CSF represents only 1.6% of Euclidean distance", fc="white", ec=STEEL)
    _arrow(ax, 0.255, 0.638, 0.255, 0.612, STEEL)
    _box(ax, 0.06, 0.536, 0.39, 0.072, "ILHHO Optimizer (Eqs. 6-28)",
         "IM chaotic init  •  Linear escape energy E = 2E₀(1-t/T)\nFixed LEO trigger (rand < 0.66)  •  Greedy replacement", fc="#E8F0FA", ec=STEEL)
    _arrow(ax, 0.255, 0.536, 0.255, 0.510, STEEL)
    _box(ax, 0.06, 0.436, 0.39, 0.070, "V-Shaped Transfer & Fitness (Eqs. 29-31)",
         "T(x) = |x/√(1+x²)|  •  Bit-flip update (rand ∈ [0,1])\nFitness = 0.95·(1 - Acc) + 0.05·(f / F)", fc="#E8F0FA", ec=STEEL)
    _arrow(ax, 0.255, 0.436, 0.255, 0.410, STEEL)
    _box(ax, 0.06, 0.336, 0.39, 0.070, "Single-Kernel KELM (Eqs. 1-5)",
         "Fixed C=88, σ=1024 bandwidth (literal γ=1024 underflows!)\nInner 3-fold CV accuracy  •  Unweighted classes", fc="#FDF3E3", ec=GOLD, tc="#7C5808")
    _arrow(ax, 0.255, 0.336, 0.255, 0.310, STEEL)
    _box(ax, 0.06, 0.270, 0.39, 0.038, "Output: Predictions + Selected Mask (High f)", fc="#E2E8F0", ec=NAVY, title_fs=7.6)

    # RIGHT: Improved Pipeline
    bg_r = FancyBboxPatch((0.52, 0.255), 0.45, 0.51, boxstyle="round,pad=0.008,rounding_size=0.015",
                          facecolor="#F2FAF8", edgecolor=TEAL, linewidth=1.5)
    ax.add_patch(bg_r)
    ax.text(0.745, 0.742, "IMPROVED: ILHHO-MK-KELM++", ha="center", fontsize=9.8, fontweight="bold", color=TEAL)
    ax.text(0.745, 0.721, "(4 Targeted Algorithmic & Mathematical Enhancements)", ha="center", fontsize=7.0, color=TEAL)

    _box(ax, 0.55, 0.638, 0.39, 0.068, "Modality-Aware Feature Partitions",
         "Separate kernels K_MRI, K_PET, K_CSF normalized by\nactive dim / median distance (prevents CSF drowning)", fc="white", ec=TEAL, tc=TEAL)
    _arrow(ax, 0.745, 0.638, 0.745, 0.612, TEAL)
    _box(ax, 0.55, 0.536, 0.39, 0.072, "Enhancement 1: Adaptive ILHHO++",
         "Cosine energy E = 2E₀·cos(πt/2T)^1.2 + Stagnation LEO\n+ Elite Quasi-Opposition-Based Learning (QOBL)", fc="#DDF3EE", ec=TEAL, tc=TEAL)
    _arrow(ax, 0.745, 0.536, 0.745, 0.510, TEAL)
    _box(ax, 0.55, 0.436, 0.39, 0.070, "Enhancement 2: Hybrid Transfer + Balanced Fit",
         "0.65·Sigmoid + 0.35·V-shape probabilistic selection\nFitness = 0.95·(1 - (0.6·BalAcc+0.4·Acc)) + 0.05·(f/F)", fc="#DDF3EE", ec=TEAL, tc=TEAL)
    _arrow(ax, 0.745, 0.436, 0.745, 0.410, TEAL)
    _box(ax, 0.55, 0.336, 0.39, 0.070, "Enhancement 3+4: MK-W-KELM + Exact LOO",
         "K = ω₁K_MRI + ω₂K_PET + ω₃K_CSF  •  Class-weighted W\nExact closed-form LOO tuning of (C, γ, ω_m)", fc="#DDF3EE", ec=TEAL, tc=TEAL)
    _arrow(ax, 0.745, 0.336, 0.745, 0.310, TEAL)
    _box(ax, 0.55, 0.270, 0.39, 0.038, "Output: Calibrated Probabilities + Sparse ROIs", fc="#BFE8DE", ec=TEAL, tc="#0F4C44", title_fs=7.6)

    # Arrows down to Evaluation Layer
    _arrow(ax, 0.255, 0.255, 0.38, 0.214, NAVY, 1.4)
    _arrow(ax, 0.745, 0.255, 0.62, 0.214, TEAL, 1.4)

    # Bottom Evaluation Layer
    bg_b = FancyBboxPatch((0.03, 0.055), 0.94, 0.155, boxstyle="round,pad=0.006,rounding_size=0.012",
                          facecolor="#F8FAFC", edgecolor=NAVY, linewidth=1.2)
    ax.add_patch(bg_b)
    ax.text(0.50, 0.191, "COMPREHENSIVE EXPERIMENTAL EVALUATION & VERIFICATION MATRICES",
            ha="center", fontsize=8.4, fontweight="bold", color=NAVY)
    _box(ax, 0.05, 0.076, 0.205, 0.095, "Optimization Suite",
         "12 CEC2014-style F1-F12\n10 MHAs • D=30 • 15 runs\nFriedman & Wilcoxon tests\nBalance, Diversity, Sensitivity", fc="#EEF3F9", ec=STEEL, title_fs=7.6, body_fs=6.2)
    _box(ax, 0.28, 0.076, 0.21, 0.095, "Classification Matrices",
         "AD vs NC • MCI vs AD • MCI vs NC\n7 modality combos + Ablation\nAcc, BalAcc, Sens, Spec, Prec\nF1, MCC, Kappa, ROC/AUC, CM", fc="#E6F4F1", ec=TEAL, tc=TEAL, title_fs=7.6, body_fs=6.2)
    _box(ax, 0.515, 0.076, 0.21, 0.095, "Baselines & Real Data",
         "BP, CART, RF, AdaBoost, SVM, ELM\nKernel-γ underflow diagnostic\nReal UCI Breast Cancer (N=569)\n10-fold wall-clock timing", fc="#FDF3E3", ec=GOLD, tc="#7C5808", title_fs=7.6, body_fs=6.2)
    _box(ax, 0.75, 0.076, 0.20, 0.095, "Biomarker & SOTA",
         "93 MRI + 93 PET ROI frequency\nOverlap with paper R69/R30/R80\n& R44/R41/R68/R88\nPaper Table 23 SOTA reference", fc="#F1EFFA", ec=PURPLE, tc=PURPLE, title_fs=7.6, body_fs=6.2)

    ax.text(0.5, 0.022,
            "Disclosure: ADNI raw patient scans require registration/DUA; offline experiments use a clearly tagged synthetic ADNI-matched cohort (N=202) + real UCI Breast Cancer data (N=569).",
            ha="center", va="center", fontsize=6.8, color="#64748B", style="italic")

    plt.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig01_architecture.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_fig02_opt_friedman_convergence():
    fr_abl = pd.read_csv(OPT_DIR / "friedman_ablation.csv")
    fr_cls = pd.read_csv(OPT_DIR / "friedman_classical.csv")
    conv = np.load(OPT_DIR / "convergence_curves.npz")

    fig = plt.figure(figsize=(10.6, 7.2), dpi=260)
    gs = fig.add_gridspec(2, 3, height_ratios=[0.95, 1.15], hspace=0.42, wspace=0.30)

    # Panel A: Ablation Friedman Rank
    ax1 = fig.add_subplot(gs[0, 0:1])
    d1 = fr_abl.sort_values("Avg_Friedman_Rank", ascending=True)
    colors1 = [TEAL if a == "ILHHO++" else STEEL if a == "ILHHO" else SLATE for a in d1["Algorithm"]]
    bars = ax1.barh(d1["Algorithm"][::-1], d1["Avg_Friedman_Rank"][::-1], color=colors1[::-1], height=0.62)
    for b, val in zip(bars, d1["Avg_Friedman_Rank"][::-1]):
        ax1.text(val + 0.06, b.get_y() + b.get_height() / 2, f"{val:.2f}", va="center", fontsize=7.5, fontweight="bold")
    ax1.set_xlim(0, max(d1["Avg_Friedman_Rank"]) * 1.28)
    ax1.set_title("(a) Ablation Friedman Rank\n(Lower is Better)")
    ax1.grid(axis="x")

    # Panel B: Classical vs ILHHO / ILHHO++ Friedman Rank
    ax2 = fig.add_subplot(gs[0, 1:3])
    d2 = fr_cls.sort_values("Avg_Friedman_Rank", ascending=True)
    colors2 = [TEAL if a == "ILHHO++" else STEEL if a == "ILHHO" else "#94A3B8" for a in d2["Algorithm"]]
    bars2 = ax2.barh(d2["Algorithm"][::-1], d2["Avg_Friedman_Rank"][::-1], color=colors2[::-1], height=0.62)
    for b, val in zip(bars2, d2["Avg_Friedman_Rank"][::-1]):
        ax2.text(val + 0.08, b.get_y() + b.get_height() / 2, f"{val:.2f}", va="center", fontsize=7.5, fontweight="bold")
    ax2.set_xlim(0, max(d2["Avg_Friedman_Rank"]) * 1.20)
    ax2.set_title(f"(b) Classical MHAs vs. ILHHO & ILHHO++ Friedman Rank  (χ² = {d2['Friedman_Chi2'].iloc[0]:.2f}, p = {d2['Friedman_p'].iloc[0]:.1e})")
    ax2.set_xlabel("Average Friedman Rank across 12 Shifted-Rotated Functions (D=30, 15 runs)")
    ax2.grid(axis="x")

    # Bottom row: 3 representative convergence curves
    panels = [("F1", "F1: Elliptic (Unimodal)"), ("F6", "F6: Rastrigin (Multimodal)"), ("F10", "F10: Hybrid (Schw+Rast+Ellip)")]
    plot_algs = [("ILHHO++", TEAL, "-", 2.0), ("ILHHO", STEEL, "-", 1.6), ("HHO", GOLD, "--", 1.3),
                 ("GWO", PURPLE, "-.", 1.2), ("PSO", CORAL, ":", 1.3), ("SCA", GRAY, ":", 1.1)]
    x_fe = np.linspace(0, 6000, 100)
    for idx, (fcode, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        for aname, col, ls, lw in plot_algs:
            key = f"{fcode}_{aname}"
            if key in conv:
                y = np.maximum(conv[key], 1e-3)
                ax.semilogy(x_fe, y, label=aname, color=col, linestyle=ls, linewidth=lw)
        ax.set_title(title)
        ax.set_xlabel("Function Evaluations (FEs)")
        if idx == 0:
            ax.set_ylabel("Mean Best Fitness (log scale)")
        ax.grid(True, which="both", alpha=0.5)
        if idx == 2:
            ax.legend(loc="upper right", ncol=2, fontsize=6.6)

    fig.savefig(FIG_DIR / "fig02_opt_friedman_convergence.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig03_opt_balance_diversity():
    with open(OPT_DIR / "balance_diversity.json", "r", encoding="utf-8") as f:
        bal = json.load(f)

    funcs = [("F2", "F2: Bent Cigar"), ("F4", "F4: Rosenbrock"), ("F10", "F10: Hybrid")]
    fig, axes = plt.subplots(3, 3, figsize=(10.2, 7.0), dpi=260)
    for row, (fc, ftitle) in enumerate(funcs):
        for col_i, aname in enumerate(["ILHHO", "ILHHO++"]):
            ax = axes[row, col_i]
            d = bal[f"{fc}_{aname}"]
            it = np.arange(len(d["exploration_pct"]))
            ax.plot(it, d["exploration_pct"], color=STEEL, lw=1.4, label=f"Exploration (avg {np.mean(d['exploration_pct']):.1f}%)")
            ax.plot(it, d["exploitation_pct"], color=CORAL, lw=1.4, label=f"Exploitation (avg {np.mean(d['exploitation_pct']):.1f}%)")
            ax.set_ylim(-2, 105)
            ax.grid(True)
            if row == 0:
                ax.set_title(f"{aname}: Explore vs Exploit")
            if col_i == 0:
                ax.set_ylabel(f"{ftitle}\nPercentage (%)")
            if row == 2:
                ax.set_xlabel("Iteration")
            ax.legend(loc="center right", fontsize=6.0)

        ax_d = axes[row, 2]
        for aname, col_c, ls in [("HHO", GOLD, "--"), ("ILHHO", STEEL, "-"), ("ILHHO++", TEAL, "-")]:
            d = bal[f"{fc}_{aname}"]
            ax_d.plot(np.arange(len(d["diversity"])), d["diversity"], label=aname, color=col_c, linestyle=ls, lw=1.5)
        ax_d.grid(True)
        if row == 0:
            ax_d.set_title("Population Diversity Comparison")
        if row == 2:
            ax_d.set_xlabel("Iteration")
        ax_d.set_ylabel("Mean Abs Dev.")
        ax_d.legend(loc="upper right", fontsize=6.5)

    plt.tight_layout(h_pad=1.0, w_pad=0.9)
    fig.savefig(FIG_DIR / "fig03_opt_balance_diversity.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig04_opt_sensitivity():
    pop_df = pd.read_csv(OPT_DIR / "sensitivity_pop_size.csv")
    fe_df = pd.read_csv(OPT_DIR / "sensitivity_max_fes.csv")

    fig, axes = plt.subplots(2, 4, figsize=(10.6, 5.0), dpi=260)
    funcs = ["F3", "F5", "F10", "F11"]
    styles = [("HHO", GOLD, "--", "o"), ("ILHHO", STEEL, "-", "s"), ("ILHHO++", TEAL, "-", "^")]

    for ci, fc in enumerate(funcs):
        ax1 = axes[0, ci]
        sub = pop_df[pop_df["Function"] == fc]
        for aname, col, ls, mk in styles:
            s2 = sub[sub["Algorithm"] == aname].sort_values("PopSize")
            ax1.plot(s2["PopSize"], s2["Mean"], label=aname, color=col, linestyle=ls, marker=mk, ms=4.5, lw=1.4)
        ax1.set_title(f"{fc} — Pop Size")
        ax1.set_xlabel("Population Size")
        if ci == 0:
            ax1.set_ylabel("Mean Best Fitness")
        ax1.set_yscale("log")
        ax1.grid(True, which="both", alpha=0.5)

        ax2 = axes[1, ci]
        subf = fe_df[fe_df["Function"] == fc]
        for aname, col, ls, mk in styles:
            s2 = subf[subf["Algorithm"] == aname].sort_values("MaxFEs")
            ax2.plot(s2["MaxFEs"], s2["Mean"], label=aname, color=col, linestyle=ls, marker=mk, ms=4.5, lw=1.4)
        ax2.set_title(f"{fc} — Eval Budget")
        ax2.set_xlabel("Max FEs")
        if ci == 0:
            ax2.set_ylabel("Mean Best Fitness")
        ax2.set_yscale("log")
        ax2.grid(True, which="both", alpha=0.5)
        if ci == 3:
            ax1.legend(fontsize=6.5)

    plt.tight_layout(h_pad=1.3, w_pad=0.9)
    fig.savefig(FIG_DIR / "fig04_opt_sensitivity.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig05_gamma_diagnostic():
    df = pd.read_csv(CLS_DIR / "gamma_diagnostic.csv")
    tasks = ["AD vs. NC", "MCI vs. AD", "MCI vs. NC"]
    settings = df["Setting"].unique().tolist()
    short_names = ["Literal γ=1024\n(Eq. 5)", "Bandwidth\nσ=1024", "Heuristic\nγ=1/d", "Balanced\nγ=0.01, C=10"]
    cols = [CORAL, GOLD, STEEL, TEAL]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), dpi=260)
    x = np.arange(len(settings))
    w = 0.25

    for idx, tname in enumerate(tasks):
        ax = axes[idx]
        sub = df[df["Task"] == tname].set_index("Setting").loc[settings]
        b1 = ax.bar(x - w, sub["Accuracy_mean"], w, label="Accuracy", color=STEEL)
        b2 = ax.bar(x, sub["BalancedAcc_mean"], w, label="Balanced Acc", color=TEAL)
        b3 = ax.bar(x + w, sub["MCC_mean"], w, label="MCC", color=GOLD)
        for bars in (b1, b2, b3):
            for br in bars:
                v = br.get_height()
                ax.text(br.get_x() + br.get_width() / 2, max(v, 0) + 0.018, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=5.8, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=6.8)
        ax.set_ylim(-0.08, 1.18)
        ax.axhline(0, color="#64748B", lw=0.7)
        ax.set_title(f"{tname}")
        if idx == 0:
            ax.set_ylabel("Score (10-Fold CV Mean)")
            ax.legend(loc="upper left", fontsize=6.8)
        ax.grid(axis="y")

    fig.suptitle("Diagnostic Proof: Why Literal γ = 1024 in exp(−γ‖x−y‖²) Collapses the RBF Kernel",
                 fontsize=10.5, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig05_gamma_diagnostic.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig06_multimodal_comparison():
    df = pd.read_csv(CLS_DIR / "modality_comparison_base_vs_improved.csv")
    paper = pd.read_csv(CLS_DIR / "paper_modality_tables_19_22.csv")
    mods = ["MRI", "PET", "CSF", "MRI+PET", "MRI+CSF", "PET+CSF", "MRI+PET+CSF"]
    tasks = ["AD vs. NC", "MCI vs. AD", "MCI vs. NC"]
    metrics = [("Accuracy", "Accuracy"), ("BalancedAcc", "Balanced Acc."), ("MCC", "MCC")]

    fig, axes = plt.subplots(3, 3, figsize=(10.8, 7.6), dpi=260)
    x = np.arange(len(mods))
    w = 0.27

    for ri, tname in enumerate(tasks):
        for ci, (mkey, mlabel) in enumerate(metrics):
            ax = axes[ri, ci]
            base_s = df[(df["Task"] == tname) & (df["Model"] == "Base ILHHO-KELM")].set_index("Modality").loc[mods]
            imp_s = df[(df["Task"] == tname) & (df["Model"] == "Improved ILHHO-MK-KELM++")].set_index("Modality").loc[mods]
            ax.bar(x - w / 2, base_s[f"{mkey}_mean"], w, color=STEEL, label="Base ILHHO-KELM (Py)")
            ax.bar(x + w / 2, imp_s[f"{mkey}_mean"], w, color=TEAL, label="Improved MK-KELM++ (Py)")
            if mkey in ("Accuracy", "MCC"):
                ps = paper[(paper["Task"] == tname) & (paper["Metric"] == mkey)].set_index("Modality").loc[mods]
                ax.plot(x, ps["Paper_Mean"], color=GOLD, marker="D", ms=4.2, lw=1.3, linestyle="--", label="Paper ADNI Ref.")
            ax.set_xticks(x)
            ax.set_xticklabels(["M", "P", "C", "M+P", "M+C", "P+C", "All"], fontsize=7.0)
            ax.set_ylim(0 if mkey != "MCC" else -0.05, 1.10)
            ax.grid(axis="y")
            if ri == 0:
                ax.set_title(mlabel)
            if ci == 0:
                ax.set_ylabel(f"{tname}\nScore")
            if ri == 0 and ci == 2:
                ax.legend(loc="lower right", fontsize=6.1)

    fig.suptitle("Modality Fusion Matrix: Synthetic ADNI-Matched Cohort (Bars) vs. Verbatim Paper ADNI (Dashed Gold)",
                 fontsize=10.2, fontweight="bold", color=NAVY, y=1.01)
    plt.tight_layout(h_pad=1.0, w_pad=0.8)
    fig.savefig(FIG_DIR / "fig06_multimodal_comparison.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig07_improvement_ablation():
    df = pd.read_csv(CLS_DIR / "ablation_improvements.csv")
    tasks = ["AD vs. NC", "MCI vs. AD", "MCI vs. NC"]
    stages = ["1. HHO + Base KELM", "2. Paper Base ILHHO-KELM", "3. + ILHHO++ (Cosine+QOBL+AdaptLEO)",
              "4. + LOO-Tuned RBF KELM", "5. + Weighted KELM & Balanced Fit", "6. + Multi-Kernel MK-W-KELM (Full)"]
    short = ["S1\nHHO", "S2\nBase", "S3\nOpt++", "S4\nLOO", "S5\nW-K", "S6\nMK++"]

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.6), dpi=260)
    x = np.arange(len(stages))
    w = 0.25
    t_cols = {"AD vs. NC": NAVY, "MCI vs. AD": CORAL, "MCI vs. NC": TEAL}

    for ci, (col_key, title) in enumerate([("Accuracy_mean", "Accuracy"), ("BalancedAcc_mean", "Balanced Acc."),
                                           ("MCC_mean", "MCC"), ("AvgSelected", "Selected Features (of 189)")]):
        ax = axes[ci]
        for ti, tn in enumerate(tasks):
            sub = df[df["Task"] == tn].set_index("Stage").loc[stages]
            ax.bar(x + (ti - 1) * w, sub[col_key], w, color=t_cols[tn], label=tn)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=6.4)
        ax.set_title(title)
        ax.grid(axis="y")
        if col_key != "AvgSelected":
            ax.set_ylim(0.55, 1.03)
        else:
            ax.axhline(189, color=GRAY, ls="--", lw=0.9)
            ax.set_ylim(0, 205)
        if ci == 0:
            ax.legend(fontsize=6.5, loc="lower right")

    fig.suptitle("Step-by-Step Improvement Ablation (MRI + PET + CSF, 10-Fold Stratified CV)",
                 fontsize=10.5, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig07_improvement_ablation.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig08_confusion_matrices():
    with open(CLS_DIR / "confusion_matrices.json", "r", encoding="utf-8") as f:
        cms = json.load(f)

    cols = [
        ("AD_vs_NC", "AD vs. NC", ["NC", "AD"]),
        ("MCI_vs_AD", "MCI vs. AD", ["MCI", "AD"]),
        ("MCI_vs_NC", "MCI vs. NC", ["NC", "MCI"]),
        ("BreastCancer", "Real Breast Cancer", ["Benign", "Malign."]),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.2), dpi=260)
    for ci, (slug, title, labels) in enumerate(cols):
        v_imp = "imp_weighted" if slug == "BreastCancer" else "imp_full"
        for ri, (vk, rlabel, cmap) in enumerate([("base", "Base ILHHO-KELM", "Blues"), (v_imp, "Improved ++", "Greens")]):
            ax = axes[ri, ci]
            cm = np.array(cms[f"{slug}_{vk}"], dtype=int)
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(cm_norm, cmap=cmap, vmin=0.0, vmax=1.0)
            for i in range(2):
                for j in range(2):
                    txt_col = "white" if cm_norm[i, j] > 0.55 else "#1E293B"
                    ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)",
                            ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col)
            ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=7.5)
            ax.set_yticks([0, 1]); ax.set_yticklabels(labels, fontsize=7.5)
            if ri == 0:
                ax.set_title(title, fontsize=9.0, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(f"{rlabel}\nTrue Label", fontsize=7.8, fontweight="bold")
            if ri == 1:
                ax.set_xlabel("Predicted Label", fontsize=7.5)

    plt.tight_layout(h_pad=1.0, w_pad=0.9)
    fig.savefig(FIG_DIR / "fig08_confusion_matrices.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig09_roc_curves():
    roc = np.load(CLS_DIR / "roc_curves.npz")
    cols = [
        ("AD_vs_NC", "AD vs. NC (MRI+PET+CSF)", "imp_full"),
        ("MCI_vs_AD", "MCI vs. AD (MRI+PET+CSF)", "imp_full"),
        ("MCI_vs_NC", "MCI vs. NC (MRI+PET+CSF)", "imp_full"),
        ("BreastCancer", "Real UCI Breast Cancer", "imp_weighted"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.1), dpi=260)
    for ci, (slug, title, v_imp) in enumerate(cols):
        ax = axes[ci]
        fpr_b, tpr_b, auc_b = roc[f"{slug}_base_fpr"], roc[f"{slug}_base_tpr"], float(roc[f"{slug}_base_auc"][0])
        fpr_i, tpr_i, auc_i = roc[f"{slug}_{v_imp}_fpr"], roc[f"{slug}_{v_imp}_tpr"], float(roc[f"{slug}_{v_imp}_auc"][0])
        ax.plot(fpr_b, tpr_b, color=STEEL, lw=1.7, ls="--", label=f"Base (AUC={auc_b:.3f})")
        ax.plot(fpr_i, tpr_i, color=TEAL, lw=2.0, label=f"Improved (AUC={auc_i:.3f})")
        ax.plot([0, 1], [0, 1], color="#CBD5E1", lw=0.9, ls=":")
        ax.set_title(title, fontsize=8.2)
        ax.set_xlabel("False Positive Rate")
        if ci == 0:
            ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=6.6)
        ax.grid(True)

    plt.tight_layout(w_pad=0.8)
    fig.savefig(FIG_DIR / "fig09_roc_curves.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig10_baseline_boxplots():
    folds = pd.read_csv(CLS_DIR / "baseline_fold_scores.csv")
    order = ["BP (MLP)", "CART", "RandomF", "AdaBoost", "SVM (RBF)", "ELM", "Base ILHHO-KELM", "Improved ILHHO-MK-KELM++"]
    short = ["BP", "CART", "RF", "AdaB", "SVM", "ELM", "Base\nILHHO", "Impr.\nMK++"]
    metrics = ["Accuracy", "Sensitivity", "Specificity", "Precision", "MCC"]

    # Hardest task boxplots (Paper Fig. 17 style) + Summary heatmap across 3 tasks
    fig = plt.figure(figsize=(10.8, 6.6), dpi=260)
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.28)
    sub_hard = folds[folds["Task"] == "MCI vs. AD"]

    colors = ["#CBD5E1"] * 6 + [STEEL, TEAL]
    for idx, met in enumerate(metrics):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        data = [sub_hard[sub_hard["Model"] == m][met].to_numpy() for m in order]
        bp = ax.boxplot(data, patch_artist=True, widths=0.62,
                        medianprops={"color": "#1E293B", "linewidth": 1.3},
                        flierprops={"marker": "o", "markersize": 3.0})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_edgecolor(NAVY)
            patch.set_linewidth(0.8)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(short, fontsize=6.4)
        ax.set_title(f"MCI vs. AD — {met}")
        ax.grid(axis="y")
        ax.set_ylim(0.0 if met != "MCC" else -0.1, 1.08)

    # Panel 6: Mean Balanced Accuracy heatmap across all 3 tasks x 8 models
    ax_h = fig.add_subplot(gs[1, 2])
    tasks = ["AD vs. NC", "MCI vs. AD", "MCI vs. NC"]
    mat = np.zeros((len(order), len(tasks)))
    for i, m in enumerate(order):
        for j, t in enumerate(tasks):
            mat[i, j] = folds[(folds["Model"] == m) & (folds["Task"] == t)]["BalancedAcc"].mean()
    im = ax_h.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.60, vmax=1.0)
    for i in range(len(order)):
        for j in range(len(tasks)):
            tc = "white" if mat[i, j] > 0.83 else "#0F172A"
            ax_h.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=6.8, color=tc, fontweight="bold")
    ax_h.set_xticks(range(3)); ax_h.set_xticklabels(["AD/NC", "MCI/AD", "MCI/NC"], fontsize=7.0)
    ax_h.set_yticks(range(len(order))); ax_h.set_yticklabels(["BP", "CART", "RF", "AdaB", "SVM", "ELM", "Base", "MK++"], fontsize=6.8)
    ax_h.set_title("Mean Balanced Acc. Matrix")

    fig.savefig(FIG_DIR / "fig10_baseline_boxplots.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig11_roi_selection():
    df = pd.read_csv(CLS_DIR / "roi_selection_ad_nc.csv")
    paper_mri_ids = {f"MRI_{r[0]}" for r in PAPER_TOP_MRI_ROIS}
    paper_pet_ids = {f"PET_{r[0]}" for r in PAPER_TOP_PET_ROIS}

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.8), dpi=260)
    for ax, mod, pset, title in [
        (axes[0], "MRI", paper_mri_ids, "MRI Modal — Top 15 Most Selected ROIs (AD vs. NC, 10 Folds)"),
        (axes[1], "PET", paper_pet_ids, "PET Modal — Top 15 Most Selected ROIs (AD vs. NC, 10 Folds)"),
    ]:
        sub = df[df["Modality"] == mod].sort_values(["Improved_Count_of_10", "Base_Count_of_10"], ascending=False).head(15)
        labels = [f"{r['Feature'].replace(mod + '_', '')} ({r['Region_Name'][:22]})" for _, r in sub.iterrows()]
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["Base_Count_of_10"], w, label="Base ILHHO-KELM", color=STEEL)
        bar_cols = [GOLD if f in pset else TEAL for f in sub["Feature"]]
        ax.bar(x + w / 2, sub["Improved_Count_of_10"], w, label="Improved ++ (Gold = Paper Top ROI)", color=bar_cols)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=6.5)
        ax.set_ylim(0, 11.4)
        ax.set_ylabel("Folds Selected (/10)")
        ax.set_title(title)
        ax.grid(axis="y")
        if mod == "MRI":
            ax.legend(loc="upper right", fontsize=7.0)

    plt.tight_layout(h_pad=1.5)
    fig.savefig(FIG_DIR / "fig11_roi_selection.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig12_sota_and_timing():
    sota = pd.read_csv(CLS_DIR / "sota_reference_table23.csv")
    timing = pd.read_csv(CLS_DIR / "timing_comparison.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=260, gridspec_kw={"width_ratios": [1.45, 1.0]})

    methods = sota["Method"].tolist()[::-1]
    y = np.arange(len(methods))
    h = 0.26
    ad_nc = sota["AD_vs_NC"].tolist()[::-1]
    mci_ad = sota["MCI_vs_AD"].fillna(0).tolist()[::-1]
    mci_nc = sota["MCI_vs_NC"].fillna(0).tolist()[::-1]
    ad_cols = [GOLD if "Sheng" in m else NAVY for m in methods]
    ax1.barh(y + h, ad_nc, h, color=ad_cols, label="AD vs. NC (Gold = Sheng 2024)")
    ax1.barh(y, mci_ad, h, color=CORAL, alpha=0.85, label="MCI vs. AD")
    ax1.barh(y - h, mci_nc, h, color=TEAL, alpha=0.85, label="MCI vs. NC")
    ax1.set_yticks(y); ax1.set_yticklabels(methods, fontsize=6.9)
    ax1.set_xlim(0.55, 1.06)
    ax1.set_xlabel("Reported Accuracy (ADNI Literature, Table 23)")
    ax1.set_title("(a) Verbatim Literature SOTA Comparison")
    ax1.legend(loc="lower right", fontsize=6.3)
    ax1.grid(axis="x")

    # Right: Timing comparison (mean 10-fold total seconds across 3 tasks)
    t_avg = timing.groupby("Model", as_index=False)["Total10Fold_s"].mean().sort_values("Total10Fold_s", ascending=True)
    tc = [TEAL if "Improved" in m else STEEL if "Base" in m else "#94A3B8" for m in t_avg["Model"]]
    bars = ax2.barh(t_avg["Model"], t_avg["Total10Fold_s"], color=tc, height=0.62)
    for br, val in zip(bars, t_avg["Total10Fold_s"]):
        ax2.text(val + max(t_avg["Total10Fold_s"]) * 0.02, br.get_y() + br.get_height() / 2,
                 f"{val:.2f}s", va="center", fontsize=6.8, fontweight="bold")
    ax2.set_xlim(0, max(t_avg["Total10Fold_s"]) * 1.24)
    ax2.set_xlabel("Mean 10-Fold Wall-Clock Time (s)")
    ax2.set_title("(b) Computational Timing (Python, 3 Tasks Avg)")
    ax2.grid(axis="x")

    plt.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / "fig12_sota_and_timing.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_fig13_darwin_real():
    df = pd.read_csv(CLS_DIR / "darwin_results.csv")
    topf = pd.read_csv(CLS_DIR / "darwin_top_features.csv").head(12)
    with open(CLS_DIR / "darwin_confusion_matrices.json", "r", encoding="utf-8") as f:
        cms = json.load(f)
    roc = np.load(CLS_DIR / "darwin_roc_curves.npz")

    fig = plt.figure(figsize=(10.8, 6.2), dpi=260)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.45, wspace=0.32)

    # Panel A: Model comparison (Acc & AUC) spanning 2 cols
    ax1 = fig.add_subplot(gs[0, 0:2])
    ds = df.sort_values("Accuracy_mean", ascending=True)
    y = np.arange(len(ds))
    h = 0.36
    cols_a = [TEAL if "Improved" in m or "LOO-Tuned" in m else STEEL if "Base ILHHO" in m else "#94A3B8" for m in ds["Model"]]
    ax1.barh(y - h / 2, ds["Accuracy_mean"], h, color=cols_a, label="Accuracy (Mean 10-Fold)")
    ax1.barh(y + h / 2, ds["OOF_AUC"], h, color=GOLD, alpha=0.80, label="OOF AUC")
    for yi, acc, auc in zip(y, ds["Accuracy_mean"], ds["OOF_AUC"]):
        ax1.text(acc + 0.004, yi - h / 2, f"{acc:.3f}", va="center", fontsize=6.0)
        ax1.text(auc + 0.004, yi + h / 2, f"{auc:.3f}", va="center", fontsize=6.0)
    ax1.set_yticks(y); ax1.set_yticklabels(ds["Model"], fontsize=6.7)
    ax1.set_xlim(0.65, 1.06)
    ax1.set_title("(a) Real UCI DARWIN Alzheimer's Benchmark (N=174, 450 Features)")
    ax1.legend(loc="lower right", fontsize=6.5)
    ax1.grid(axis="x")

    # Panel B: ROC curve
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(roc["DARWIN_base_fpr"], roc["DARWIN_base_tpr"], color=STEEL, ls="--", lw=1.7,
             label=f"Base ILHHO (AUC={float(roc['DARWIN_base_auc'][0]):.3f})")
    ax2.plot(roc["DARWIN_imp_weighted_fpr"], roc["DARWIN_imp_weighted_tpr"], color=TEAL, lw=2.0,
             label=f"Improved ++ (AUC={float(roc['DARWIN_imp_weighted_auc'][0]):.3f})")
    ax2.plot([0, 1], [0, 1], color="#CBD5E1", ls=":", lw=0.9)
    ax2.set_title("(b) ROC Curves (OOF)")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right", fontsize=6.4)
    ax2.grid(True)

    # Panel C & D: Confusion matrices
    for idx, (vk, title, cmap) in enumerate([("base", "(c) CM: Base ILHHO-KELM", "Blues"),
                                             ("imp_weighted", "(d) CM: Improved ILHHO-W-KELM++", "Greens")]):
        axc = fig.add_subplot(gs[1, idx])
        cm = np.array(cms[f"DARWIN_{vk}"], dtype=int)
        cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        axc.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                tc = "white" if cmn[i, j] > 0.55 else "#1E293B"
                axc.text(j, i, f"{cm[i, j]}\n({cmn[i, j]*100:.1f}%)", ha="center", va="center",
                         fontsize=8.0, fontweight="bold", color=tc)
        axc.set_xticks([0, 1]); axc.set_xticklabels(["Healthy", "AD"])
        axc.set_yticks([0, 1]); axc.set_yticklabels(["Healthy", "AD"])
        axc.set_xlabel("Predicted Label")
        if idx == 0:
            axc.set_ylabel("True Label")
        axc.set_title(title, fontsize=8.3)

    # Panel E: Top 12 selected handwriting features
    axf = fig.add_subplot(gs[1, 2])
    yf = np.arange(len(topf))[::-1]
    axf.barh(yf - 0.18, topf["Base_Count_of_10"], 0.36, color=STEEL, label="Base")
    axf.barh(yf + 0.18, topf["Improved_Count_of_10"], 0.36, color=TEAL, label="Improved ++")
    axf.set_yticks(yf); axf.set_yticklabels(topf["Feature"], fontsize=6.0)
    axf.set_xlim(0, 11.5)
    axf.set_xlabel("Folds Selected (/10)")
    axf.set_title("(e) Top 12 Selected Features", fontsize=8.3)
    axf.legend(loc="lower right", fontsize=6.0)
    axf.grid(axis="x")

    fig.savefig(FIG_DIR / "fig13_darwin_real.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def main():
    print("[PLOTS] Generating 13 high-resolution figures...", flush=True)
    for fn in (
        plot_fig01_architecture,
        plot_fig02_opt_friedman_convergence,
        plot_fig03_opt_balance_diversity,
        plot_fig04_opt_sensitivity,
        plot_fig05_gamma_diagnostic,
        plot_fig06_multimodal_comparison,
        plot_fig07_improvement_ablation,
        plot_fig08_confusion_matrices,
        plot_fig09_roc_curves,
        plot_fig10_baseline_boxplots,
        plot_fig11_roi_selection,
        plot_fig12_sota_and_timing,
        plot_fig13_darwin_real,
    ):
        fn()
        print(f"  -> saved {fn.__name__}", flush=True)
    print(f"[PLOTS] Done! All figures in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
