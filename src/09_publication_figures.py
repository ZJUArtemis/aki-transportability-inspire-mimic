#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: 09_publication_figures.py | Topic: 0B
Purpose: Regenerate all manuscript figures to Critical Care / BMC standards.
         600 DPI · DejaVu Sans (Arial substitute) · Okabe-Ito palette
         Single col = 8.5 cm (3.35 in)  Double col = 17.5 cm (6.89 in)
"""
import gc, logging, pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, auc as sk_auc
import xgboost as xgb_lib

# ── Paths ─────────────────────────────────────────────────────────────────────
WORK       = Path(__file__).resolve().parent.parent
OUT_FIG    = WORK / "outputs/figures"          # backup copies
OUT_MSC    = WORK / "manuscript/figures"       # LaTeX-ready copies
METRICS    = WORK / "outputs/metrics"
MODELS     = WORK / "models"
PROC       = WORK / "data/processed"

for d in [OUT_FIG, OUT_MSC]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger()

# ── Global style ──────────────────────────────────────────────────────────────
FONT      = "DejaVu Sans"   # Arial substitute (available without install)
DPI       = 600
COL1      = 3.35            # 8.5 cm single column
COL2      = 6.89            # 17.5 cm double column
LW        = 1.2
TICK_FS   = 7.5
LABEL_FS  = 8.5
TITLE_FS  = 8.5
ANNOT_FS  = 7.0
LEGEND_FS = 7.5

# Okabe-Ito colorblind-safe colours
C_INS  = "#0072B2"   # blue  → INSPIRE
C_MIM  = "#D55E00"   # vermillion → MIMIC-IV
C_LR   = "#E69F00"   # orange → Logistic Regression
C_GRNN = "#009E73"   # green  → ideal / recalibrated
C_GRAY = "#999999"   # gray   → reference / diagonal
C_PURP = "#CC79A7"   # purple → secondary recal line
C_SKY  = "#56B4E9"   # sky-blue → alternative

plt.rcParams.update({
    "font.family":        FONT,
    "font.size":          TICK_FS,
    "axes.titlesize":     TITLE_FS,
    "axes.labelsize":     LABEL_FS,
    "xtick.labelsize":    TICK_FS,
    "ytick.labelsize":    TICK_FS,
    "legend.fontsize":    LEGEND_FS,
    "legend.framealpha":  0.9,
    "legend.edgecolor":   "0.8",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.7,
    "xtick.major.width":  0.7,
    "ytick.major.width":  0.7,
    "xtick.major.size":   3,
    "ytick.major.size":   3,
    "lines.linewidth":    LW,
    "figure.dpi":         DPI,
    "savefig.dpi":        DPI,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.04,
    "pdf.fonttype":       42,
    "ps.fonttype":        42,
})


def save(name: str, fig):
    """Save to both outputs/figures/ and manuscript/figures/."""
    for d in [OUT_FIG, OUT_MSC]:
        fig.savefig(d / name)
    log.info(f"  Saved: {name}")
    plt.close(fig)


def despine(ax, left=False):
    if left:
        ax.spines["left"].set_visible(False)
        ax.yaxis.set_visible(False)


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 1 — CONSORT cohort flowchart
# ═══════════════════════════════════════════════════════════════════════════════
def fig1_consort():
    log.info("Fig 1: CONSORT flowchart")

    # Numbers from preflight_results.json (verified 2026-04-26)
    INSPIRE_NUMS = {
        "total":    130960,
        "icu":       14941,
        "creat":     12946,
        "eligible":  12855,
        "train":     10946,
        "test":       1909,
        "aki_rate":  17.74,
    }
    MIMIC_NUMS = {
        "total":    94458,
        "surgical": 55454,
        "has_proc": 23158,
        "creat":    19754,
        "eligible": 19344,
        "aki_rate": 33.63,
    }
    EXCL_I = {
        "no_icu":   130960 - 14941,
        "no_creat": 14941 - 12946,
        "dialysis": 12946 - 12855,
    }
    EXCL_M = {
        "not_surg":  94458 - 55454,
        "no_proc":   55454 - 23158,
        "no_creat":  23158 - 19754,
        "dialysis":  19754 - 19344,
    }

    fig = plt.figure(figsize=(COL2, 6.5))
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, text, color="white", ec="#333333", fs=7, bold=False):
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                               boxstyle="round,pad=0.008",
                               linewidth=0.8, edgecolor=ec, facecolor=color)
        ax.add_patch(rect)
        weight = "bold" if bold else "normal"
        ax.text(x, y, text, ha="center", va="center",
                fontsize=fs, fontweight=weight, wrap=True,
                multialignment="center")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#333333",
                                    lw=0.8, mutation_scale=8))

    def excl_box(x, y, w, h, text):
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                               boxstyle="round,pad=0.008",
                               linewidth=0.6, edgecolor="#999999",
                               facecolor="#FAFAFA", linestyle="dashed")
        ax.add_patch(rect)
        ax.text(x, y, text, ha="center", va="center",
                fontsize=6.5, color="#555555", multialignment="center")

    def side_arrow(x_main, y, x_excl):
        ax.annotate("", xy=(x_excl, y), xytext=(x_main, y),
                    arrowprops=dict(arrowstyle="-|>", color="#999999",
                                    lw=0.6, mutation_scale=7))

    # ── Left side: INSPIRE ────────────────────────────────────────────────────
    lx = 0.24   # centre x for INSPIRE column
    ex = 0.07   # exclusion boxes x

    box(lx, 0.93, 0.38, 0.08,
        f"INSPIRE (SNUH, Korea)\nAll surgeries: n = {INSPIRE_NUMS['total']:,}",
        color="#D6EAF8", bold=True)

    arrow(lx, 0.89, lx, 0.82)
    side_arrow(lx, 0.855, ex + 0.09)
    excl_box(ex, 0.855, 0.18, 0.05,
             f"No post-op ICU:\n−{EXCL_I['no_icu']:,}")

    box(lx, 0.79, 0.38, 0.07,
        f"Post-surgical ICU admissions\nn = {INSPIRE_NUMS['icu']:,}")

    arrow(lx, 0.755, lx, 0.685)
    side_arrow(lx, 0.72, ex + 0.09)
    excl_box(ex, 0.72, 0.18, 0.05,
             f"No pre-op creatinine:\n−{EXCL_I['no_creat']:,}")

    box(lx, 0.655, 0.38, 0.07,
        f"Has pre-op creatinine\nn = {INSPIRE_NUMS['creat']:,}")

    arrow(lx, 0.62, lx, 0.55)
    side_arrow(lx, 0.585, ex + 0.09)
    excl_box(ex, 0.585, 0.18, 0.05,
             f"Dialysis/ESRD:\n−{EXCL_I['dialysis']:,}")

    box(lx, 0.515, 0.38, 0.075,
        f"INSPIRE eligible cohort\nn = {INSPIRE_NUMS['eligible']:,}   (AKI: {INSPIRE_NUMS['aki_rate']:.1f}%)",
        color="#AED6F1", bold=True)

    # Split
    arrow(lx, 0.477, lx - 0.10, 0.40)
    arrow(lx, 0.477, lx + 0.10, 0.40)

    box(lx - 0.11, 0.365, 0.20, 0.07,
        f"Training set\nn = {INSPIRE_NUMS['train']:,}\n(5-fold CV)",
        color="#EBF5FB")
    box(lx + 0.11, 0.365, 0.20, 0.07,
        f"Test set (held-out)\nn = {INSPIRE_NUMS['test']:,}\nAKI: {INSPIRE_NUMS['aki_rate']:.1f}%",
        color="#EBF5FB")

    ax.text(lx, 0.29, "↓ XGBoost trained on training set\n"
            "↓ Internal validation on test set", ha="center", va="center",
            fontsize=6.5, color="#1A5276", style="italic")

    # ── Right side: MIMIC-IV ──────────────────────────────────────────────────
    rx = 0.76
    fx = 0.93

    box(rx, 0.93, 0.38, 0.08,
        f"MIMIC-IV v3.1 (BIDMC, USA)\nAll ICU stays: n = {MIMIC_NUMS['total']:,}",
        color="#FDEDEC", bold=True)

    arrow(rx, 0.89, rx, 0.82)
    side_arrow(rx, 0.855, fx - 0.09)
    excl_box(fx, 0.855, 0.14, 0.05,
             f"Non-surgical ICU:\n−{EXCL_M['not_surg']:,}")

    box(rx, 0.79, 0.38, 0.07,
        f"Surgical ICU admissions\nn = {MIMIC_NUMS['surgical']:,}")

    arrow(rx, 0.755, rx, 0.685)
    side_arrow(rx, 0.72, fx - 0.09)
    excl_box(fx, 0.72, 0.14, 0.05,
             f"No surg. procedure:\n−{EXCL_M['no_proc']:,}")

    box(rx, 0.655, 0.38, 0.07,
        f"Has surgical procedure code\nn = {MIMIC_NUMS['has_proc']:,}")

    arrow(rx, 0.62, rx, 0.55)
    side_arrow(rx, 0.575, fx - 0.09)
    excl_box(fx, 0.56, 0.14, 0.07,
             f"No pre-op creatinine:\n−{MIMIC_NUMS['has_proc'] - MIMIC_NUMS['creat']:,}\n"
             f"Dialysis/ESRD:\n−{MIMIC_NUMS['creat'] - MIMIC_NUMS['eligible']:,}")

    box(rx, 0.505, 0.38, 0.075,
        f"MIMIC-IV external cohort\nn = {MIMIC_NUMS['eligible']:,}   (AKI: {MIMIC_NUMS['aki_rate']:.1f}%)",
        color="#FADBD8", bold=True)

    arrow(rx, 0.467, rx, 0.385)
    box(rx, 0.355, 0.38, 0.065,
        "Zero-shot external validation\n(no parameter update)", color="#FDFEFE")

    ax.text(rx, 0.29, "↓ INSPIRE-trained XGBoost applied directly\n"
            "↓ Logistic recalibration on n = 300", ha="center", va="center",
            fontsize=6.5, color="#641E16", style="italic")

    # ── Centre double-headed arrow ────────────────────────────────────────────
    ax.annotate("", xy=(0.57, 0.51), xytext=(0.43, 0.51),
                arrowprops=dict(arrowstyle="<->", color="#2E86C1",
                                lw=1.0, mutation_scale=9))
    ax.text(0.50, 0.545, "Cross-continental\ntransportability",
            ha="center", va="bottom", fontsize=6.5, color="#2E86C1",
            fontweight="bold", style="italic")

    save("fig1_consort.png", fig)


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 2 — ROC curves (2-panel: INSPIRE test | MIMIC-IV external)
# ═══════════════════════════════════════════════════════════════════════════════
def fig2_roc(df_ins, df_mim):
    log.info("Fig 2: ROC curves")
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.1), sharey=True)

    datasets = [
        ("A  INSPIRE (internal test set)", df_ins, C_INS),
        ("B  MIMIC-IV (external validation)", df_mim, C_MIM),
    ]

    for ax, (title, df, c_xgb) in zip(axes, datasets):
        diag = [0, 1]
        ax.plot(diag, diag, "--", color=C_GRAY, lw=0.9, zorder=0)

        # XGBoost
        fpr_x, tpr_x, _ = roc_curve(df["aki"], df["xgb_score"])
        auc_x = sk_auc(fpr_x, tpr_x)
        ax.plot(fpr_x, tpr_x, color=c_xgb, lw=LW + 0.3,
                label=f"XGBoost  AUROC = {auc_x:.3f}")

        # Logistic Regression
        fpr_l, tpr_l, _ = roc_curve(df["aki"], df["lr_score"])
        auc_l = sk_auc(fpr_l, tpr_l)
        ax.plot(fpr_l, tpr_l, color=C_LR, lw=LW, linestyle="--",
                label=f"Logistic Reg  AUROC = {auc_l:.3f}")

        ax.set_xlabel("1 − Specificity (FPR)", fontsize=LABEL_FS)
        ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=TITLE_FS, loc="left", fontweight="bold")
        leg = ax.legend(loc="lower right", frameon=True, fontsize=LEGEND_FS)
        leg.get_frame().set_linewidth(0.5)

    axes[0].set_ylabel("Sensitivity (TPR)", fontsize=LABEL_FS)
    fig.tight_layout(w_pad=1.2)
    save("fig2_roc.png", fig)


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 3 — Calibration curves (MIMIC-IV, before recalibration)
# ═══════════════════════════════════════════════════════════════════════════════
def fig3_calibration(df_mim):
    log.info("Fig 3: Calibration (before recalibration)")
    fig, ax = plt.subplots(figsize=(COL1 + 0.3, COL1 + 0.3))

    # Reference diagonal
    ax.plot([0, 1], [0, 1], "--", color=C_GRAY, lw=0.9, label="Perfect calibration", zorder=0)

    for (col, label, color, ls) in [
        ("xgb_score", "XGBoost", C_MIM, "-"),
        ("lr_score",  "Logistic Reg", C_LR, "--"),
    ]:
        frac_pos, mean_pred = calibration_curve(df_mim["aki"], df_mim[col],
                                                n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac_pos, color=color, lw=LW,
                marker="o", markersize=4, linestyle=ls, label=label)

    ax.set_xlabel("Mean predicted probability", fontsize=LABEL_FS)
    ax.set_ylabel("Observed AKI fraction", fontsize=LABEL_FS)
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8)
    ax.set_title("A  Calibration — MIMIC-IV (zero-shot)",
                 fontsize=TITLE_FS, loc="left", fontweight="bold")
    ax.text(0.03, 0.73, "XGBoost  CalSlope = 0.49\nLogistic  CalSlope = 0.57",
            fontsize=ANNOT_FS, color="#333333", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="0.8", linewidth=0.5))
    ax.legend(fontsize=LEGEND_FS, loc="lower right")
    fig.tight_layout()
    save("fig3_calibration_before.png", fig)


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 4 — Recalibration curves (before vs after, 2-panel)
# ═══════════════════════════════════════════════════════════════════════════════
def fig4_recalibration(df_mim):
    log.info("Fig 4: Recalibration")

    # Load recalibrated scores saved by script 06
    recal_csv = METRICS / "recalibration_results.csv"
    recal_df  = pd.read_csv(recal_csv)

    # Load recal probability arrays (script 06 saves them in metrics/)
    # We recompute on the full MIMIC-IV set using saved model weights
    with open(MODELS / "xgb_inspire_trained.pkl", "rb") as f:
        xgb_model = pickle.load(f)

    FEATURE_COLS = [
        "age", "sex_female", "bmi", "baseline_creat",
        "preop_hb", "preop_albumin", "preop_bun", "preop_sodium", "preop_potassium",
        "emergency", "surgery_cat",
    ]
    df_feat = pd.read_parquet(PROC / "mimic4_features_imputed.parquet")
    X = df_feat[FEATURE_COLS]
    y = df_feat["aki"].astype(int)

    dmat = xgb_lib.DMatrix(X.values, feature_names=FEATURE_COLS)
    p_raw = xgb_model.get_booster().predict(dmat)

    # Logistic recalibration (train on n=300, apply to rest — here apply to all for display)
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression

    rng = np.random.RandomState(42)
    cal_idx  = rng.choice(len(y), size=300, replace=False)
    test_idx = np.setdiff1d(np.arange(len(y)), cal_idx)

    p_logit = np.log(p_raw[cal_idx] / (1 - p_raw[cal_idx] + 1e-9))
    lr_cal = LogisticRegression(C=1e6)
    lr_cal.fit(p_logit.reshape(-1, 1), y.values[cal_idx])

    p_logit_all = np.log(p_raw / (1 - p_raw + 1e-9))
    p_recal_lr  = lr_cal.predict_proba(p_logit_all.reshape(-1, 1))[:, 1]

    ir_cal = IsotonicRegression(out_of_bounds="clip")
    ir_cal.fit(p_raw[cal_idx], y.values[cal_idx])
    p_recal_ir = ir_cal.predict(p_raw)

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.1))

    # Panel A: calibration curves before and after
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color=C_GRAY, lw=0.9, label="Perfect")

    for (probs, label, color, ls) in [
        (p_raw,      "Zero-shot (baseline)",  C_MIM,  "-"),
        (p_recal_lr, "Logistic recalibration", C_GRNN, "-"),
        (p_recal_ir, "Isotonic regression",    C_PURP, "--"),
    ]:
        fp, mp = calibration_curve(y, probs, n_bins=10, strategy="uniform")
        ax.plot(mp, fp, color=color, lw=LW,
                marker="o", markersize=4, linestyle=ls, label=label)

    ax.set_xlabel("Mean predicted probability", fontsize=LABEL_FS)
    ax.set_ylabel("Observed AKI fraction", fontsize=LABEL_FS)
    ax.set_xlim(0, 0.7); ax.set_ylim(0, 0.7)
    ax.set_title("A  Calibration before and after recalibration",
                 fontsize=TITLE_FS, loc="left", fontweight="bold")
    ax.legend(fontsize=LEGEND_FS - 0.5, loc="upper left")

    # Panel B: bar chart of CalSlope and Brier
    ax2 = axes[1]
    methods = ["Zero-shot", "Logistic\nrecal", "Isotonic\nregression",
               "Full\nretraining"]
    cal_slopes = [0.490, 0.789, 0.522, 0.417]
    briers     = [0.247, 0.202, 0.224, 0.227]

    x  = np.arange(len(methods))
    w  = 0.36
    b1 = ax2.bar(x - w/2, cal_slopes, w, color=C_INS,  alpha=0.85, label="Cal. slope (ideal=1)")
    b2 = ax2.bar(x + w/2, briers,     w, color=C_MIM,  alpha=0.85, label="Brier score (lower=better)")
    ax2.axhline(1.0, color=C_INS,  lw=0.8, ls=":", alpha=0.7)

    for bar, val in zip(b1, cal_slopes):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=ANNOT_FS - 0.5)
    for bar, val in zip(b2, briers):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=ANNOT_FS - 0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=TICK_FS)
    ax2.set_ylim(0, 1.25)
    ax2.set_ylabel("Metric value", fontsize=LABEL_FS)
    ax2.set_title("B  Recalibration performance comparison",
                  fontsize=TITLE_FS, loc="left", fontweight="bold")
    ax2.legend(fontsize=LEGEND_FS - 0.5, loc="upper right")

    fig.tight_layout(w_pad=1.5)
    save("fig4_recalibration.png", fig)
    del p_raw, p_recal_lr, p_recal_ir, df_feat; gc.collect()


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 5 — Subgroup forest plot
# ═══════════════════════════════════════════════════════════════════════════════
def fig5_subgroup():
    log.info("Fig 5: Subgroup forest plot")
    df = pd.read_csv(METRICS / "external_subgroup_results.csv")

    # CSV names → display labels
    LABEL_MAP = {
        "Overall":          "Overall",
        "Age < 65":         "Age < 65 years",
        "Age >= 65":        "Age ≥ 65 years",
        "Female":           "Female",
        "Male":             "Male",
        "Elective":         "Elective surgery",
        "Emergency":        "Emergency surgery",
        "Cardiac (Cat 0)":  "Cardiac surgery",
        "Vascular (Cat 1)": "Vascular surgery",
        "Thoracic (Cat 2)": "Thoracic surgery",
        "Abdominal (Cat 4)":"Abdominal surgery",
        "Creat Q1 (low)":   "Creatinine Q1 (lowest)",
        "Creat Q2":         "Creatinine Q2",
        "Creat Q3":         "Creatinine Q3",
        "Creat Q4 (high)":  "Creatinine Q4 (highest)",
    }
    ORDER = list(LABEL_MAP.keys())
    df = df.set_index("subgroup").reindex(ORDER).reset_index()
    df["label"] = df["subgroup"].map(LABEL_MAP)

    # Section separators (by CSV key)
    SECTION_STARTS = {
        "Overall", "Age < 65", "Female", "Elective",
        "Cardiac (Cat 0)", "Creat Q1 (low)",
    }

    n_rows = len(df)
    height = max(4.5, n_rows * 0.38 + 1.2)
    fig, ax = plt.subplots(figsize=(COL2, height))
    ys = list(range(n_rows - 1, -1, -1))  # top to bottom
    y_map = {row: y for row, y in zip(range(n_rows), ys)}

    # Draw CI bars and diamonds
    for i, (_, row) in enumerate(df.iterrows()):
        y = y_map[i]
        lo, hi, a = row["auroc_lo"], row["auroc_hi"], row["auroc"]
        is_overall = row["subgroup"] == "Overall"

        color = C_INS if not is_overall else "#333333"
        ms    = 8 if is_overall else 5

        ax.plot([lo, hi], [y, y], "-", color=color, lw=1.2)
        ax.plot([lo, lo], [y - 0.12, y + 0.12], "-", color=color, lw=0.9)
        ax.plot([hi, hi], [y - 0.12, y + 0.12], "-", color=color, lw=0.9)

        marker = "D" if is_overall else "o"
        ax.plot(a, y, marker=marker, color=color, ms=ms, zorder=5)

        # AKI rate annotation on right
        n_str = f"n={int(row['n']):,}  ({row['aki_rate']*100:.1f}%)"
        ax.text(0.77, y, n_str, va="center", fontsize=ANNOT_FS,
                color="#555555")

        # AUROC value
        ax.text(a, y + 0.25, f"{a:.3f}", ha="center", fontsize=ANNOT_FS - 0.5,
                color=color)

    # Reference line at overall AUROC
    overall_auroc = df.loc[df["subgroup"] == "Overall", "auroc"].values[0]
    ax.axvline(overall_auroc, color=C_GRAY, lw=0.9, ls="--", zorder=0)

    # Pretty labels from label column
    labels = df["label"].tolist()
    y_positions = [y_map[i] for i in range(n_rows)]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=TICK_FS)

    # Section separator lines
    for i, (_, row) in enumerate(df.iterrows()):
        sg = row["subgroup"]
        if sg in SECTION_STARTS and sg != "Overall":
            ax.axhline(y_map[i] + 0.5, color="#cccccc", lw=0.5)

    ax.set_xlabel("AUROC [95% CI]", fontsize=LABEL_FS)
    ax.set_xlim(0.53, 0.77)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.set_title(
        "Subgroup discrimination — INSPIRE-trained XGBoost on MIMIC-IV",
        fontsize=TITLE_FS, loc="left", fontweight="bold"
    )
    ax.text(0.77, n_rows - 0.3, "  n  (AKI rate)", fontsize=ANNOT_FS,
            color="#555555", fontweight="bold")

    fig.tight_layout()
    save("fig5_subgroup.png", fig)


# ═══════════════════════════════════════════════════════════════════════════════
# Fig 6 — SHAP beeswarm (2-panel: INSPIRE | MIMIC-IV)
# ═══════════════════════════════════════════════════════════════════════════════
def fig6_shap_beeswarm():
    log.info("Fig 6: SHAP beeswarm plots")

    import shap

    FEATURE_COLS = [
        "age", "sex_female", "bmi", "baseline_creat",
        "preop_hb", "preop_albumin", "preop_bun", "preop_sodium", "preop_potassium",
        "emergency", "surgery_cat",
    ]
    FEAT_LABELS = [
        "Age (years)", "Sex (female=1)", "BMI (kg/m²)", "Pre-op Creatinine",
        "Pre-op Haemoglobin", "Pre-op Albumin", "Pre-op BUN", "Pre-op Sodium",
        "Pre-op Potassium", "Emergency Surgery", "Surgery Category",
    ]

    with open(MODELS / "xgb_inspire_trained.pkl", "rb") as f:
        xgb_model = pickle.load(f)
    booster = xgb_model.get_booster()

    results = {}
    for (parquet, key, label) in [
        (PROC / "inspire_features_imputed.parquet", "inspire", "INSPIRE"),
        (PROC / "mimic4_features_imputed.parquet",  "mimic4",  "MIMIC-IV"),
    ]:
        df_ft = pd.read_parquet(parquet)[FEATURE_COLS]
        sample = df_ft.sample(n=min(3000, len(df_ft)), random_state=42)
        dmat   = xgb_lib.DMatrix(sample.values, feature_names=FEATURE_COLS)
        sv     = booster.predict(dmat, pred_contribs=True)[:, :-1]
        results[key] = {"shap": sv, "X": sample.values, "label": label}
        del df_ft; gc.collect()

    # Sort features by INSPIRE mean |SHAP| (descending)
    mean_abs_insp = np.abs(results["inspire"]["shap"]).mean(axis=0)
    sort_idx = np.argsort(mean_abs_insp)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 4.6))

    for ax, key in zip(axes, ["inspire", "mimic4"]):
        sv  = results[key]["shap"][:, sort_idx]
        Xv  = results[key]["X"][:, sort_idx]
        lbs = [FEAT_LABELS[i] for i in sort_idx]

        plt.sca(ax)
        shap.summary_plot(sv, Xv, feature_names=lbs,
                          plot_type="dot", show=False, max_display=11,
                          color_bar=False, plot_size=None, alpha=0.5)

        ax.set_title(
            ("A  INSPIRE (training set)"
             if key == "inspire" else "B  MIMIC-IV (external validation)"),
            fontsize=TITLE_FS, loc="left", fontweight="bold"
        )
        ax.set_xlabel("SHAP value (log-odds)", fontsize=LABEL_FS)
        if key == "mimic4":
            ax.set_yticks([])
            ax.set_ylabel("")
        else:
            ax.set_ylabel("")

        # Fix tick sizes
        for item in (ax.get_xticklabels() + ax.get_yticklabels()):
            item.set_fontsize(TICK_FS)

    # Shared colour bar
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("RdBu_r"),
                                norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation="vertical",
                        fraction=0.015, pad=0.02)
    cbar.set_label("Feature value\n(low → high)", fontsize=ANNOT_FS)
    cbar.ax.tick_params(labelsize=ANNOT_FS)

    fig.tight_layout(w_pad=0.4)
    save("fig6_shap_beeswarm.png", fig)


# ═══════════════════════════════════════════════════════════════════════════════
# Fig S1 — SHAP bar chart comparison (Supplementary)
# ═══════════════════════════════════════════════════════════════════════════════
def figs1_shap_bar():
    log.info("Fig S1: SHAP bar chart")
    df = pd.read_csv(METRICS / "shap_importance.csv")

    # Sort by INSPIRE importance
    df = df.sort_values("mean_abs_shap_inspire", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(COL2, 3.8))
    x  = np.arange(len(df))
    w  = 0.38

    b1 = ax.bar(x - w/2, df["mean_abs_shap_inspire"], w,
                color=C_INS, alpha=0.85, label="INSPIRE (training)")
    b2 = ax.bar(x + w/2, df["mean_abs_shap_mimic4"],  w,
                color=C_MIM, alpha=0.85, label="MIMIC-IV (external)")

    ax.set_xticks(x)
    ax.set_xticklabels(df["feature"], rotation=38, ha="right",
                       fontsize=TICK_FS)
    ax.set_ylabel("Mean |SHAP value| (log-odds)", fontsize=LABEL_FS)
    ax.set_title("SHAP feature importance: INSPIRE vs MIMIC-IV (XGBoost, zero-shot)",
                 fontsize=TITLE_FS, loc="left", fontweight="bold")

    # Spearman ρ annotation
    from scipy.stats import spearmanr
    rho, _ = spearmanr(df["mean_abs_shap_inspire"], df["mean_abs_shap_mimic4"])
    ax.text(0.98, 0.97,
            f"Spearman ρ = {rho:.2f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=ANNOT_FS,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="0.8", linewidth=0.5))

    leg = ax.legend(fontsize=LEGEND_FS, loc="upper right", bbox_to_anchor=(0.97, 0.88))
    leg.get_frame().set_linewidth(0.5)
    fig.tight_layout()
    save("sfig1_shap_bar.png", fig)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    log.info("=== Topic 0B Step 9: Publication-quality figures (Critical Care / BMC) ===")

    # Load prediction files once, reuse across figures
    df_ins = pd.read_csv(METRICS / "inspire_test_predictions.csv").dropna()
    df_mim = pd.read_csv(METRICS / "mimic4_predictions.csv").dropna()
    # Ensure numeric types
    for col in ["aki", "xgb_score", "lr_score"]:
        df_ins[col] = pd.to_numeric(df_ins[col], errors="coerce")
        df_mim[col] = pd.to_numeric(df_mim[col], errors="coerce")
    df_ins = df_ins.dropna(subset=["aki", "xgb_score", "lr_score"])
    df_mim = df_mim.dropna(subset=["aki", "xgb_score", "lr_score"])

    log.info(f"  INSPIRE test: {len(df_ins):,} rows, AKI={df_ins['aki'].mean()*100:.1f}%")
    log.info(f"  MIMIC-IV ext: {len(df_mim):,} rows, AKI={df_mim['aki'].mean()*100:.1f}%")

    fig1_consort()
    fig2_roc(df_ins, df_mim)
    fig3_calibration(df_mim)
    fig4_recalibration(df_mim)
    fig5_subgroup()
    fig6_shap_beeswarm()
    figs1_shap_bar()

    log.info("=== All 7 publication figures saved to manuscript/figures/ ===")
    log.info(f"  DPI={DPI}, Font={FONT}, Palette=Okabe-Ito")


if __name__ == "__main__":
    main()
