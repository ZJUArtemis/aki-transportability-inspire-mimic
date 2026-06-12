#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: 05_external_validation.py | Topic: 0B | Purpose: Zero-shot external validation of INSPIRE models on MIMIC-IV
"""
import gc, json, logging, pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

# === PATH SAFETY ===
RAW_ROOTS = [
]
def safe_path(p):
    resolved = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not resolved.startswith(str(root.resolve())), f"FATAL: write to raw data: {root}"
    return Path(p)

WORK        = Path(__file__).resolve().parent.parent
OUT_PROCESSED = WORK / "data/processed"
OUT_MODELS    = WORK / "models"
OUT_METRICS   = safe_path(WORK / "outputs/metrics")
OUT_FIGURES   = safe_path(WORK / "outputs/figures")
OUT_LOGS      = safe_path(WORK / "outputs/logs")

for d in [OUT_METRICS, OUT_FIGURES, OUT_LOGS]:
    d.mkdir(parents=True, exist_ok=True)

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = OUT_LOGS / f"05_external_validation_{ts}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logging.info(f"Log: {log_file}")

SEED = 42
FEATURE_COLS = [
    "age", "sex_female", "bmi", "baseline_creat",
    "preop_hb", "preop_albumin", "preop_bun", "preop_sodium", "preop_potassium",
    "emergency", "surgery_cat",
]

SURGERY_CAT_LABELS = {
    0: "cardiac", 1: "vascular", 2: "thoracic", 3: "neurosurgical",
    4: "abdominal", 5: "genitourinary", 6: "orthopedic", 7: "other"
}


# ═══════════════════════════════════════════════════════════════════════════════
# METRIC FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def bootstrap_metrics(y_true, y_score, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y_true = np.array(y_true); y_score = np.array(y_score)
    ns = len(y_true)
    aurocs, auprcs, briers = [], [], []
    for _ in range(n):
        idx = rng.integers(0, ns, ns)
        yt, ys = y_true[idx], y_score[idx]
        if yt.sum() == 0 or yt.sum() == ns:
            continue
        aurocs.append(roc_auc_score(yt, ys))
        auprcs.append(average_precision_score(yt, ys))
        briers.append(float(np.mean((ys - yt) ** 2)))
    return (
        np.percentile(aurocs, [2.5, 50, 97.5]),
        np.percentile(auprcs, [2.5, 50, 97.5]),
        np.percentile(briers, [2.5, 50, 97.5]),
    )


def calibration_slope_intercept(y_true, y_score):
    from sklearn.linear_model import LogisticRegression as LR
    import warnings
    y_true = np.array(y_true).astype(float)
    logit = np.log(np.clip(y_score, 1e-7, 1-1e-7) / (1 - np.clip(y_score, 1e-7, 1-1e-7)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LR(penalty=None, solver="lbfgs", max_iter=1000)
        lr.fit(logit.reshape(-1, 1), y_true)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def compute_citl(y_true, y_score):
    """Calibration-in-the-large: mean(logit(predicted)) - logit(observed rate)."""
    y_true = np.array(y_true).astype(float)
    logit_pred = np.log(np.clip(y_score, 1e-7, 1-1e-7) / (1 - np.clip(y_score, 1e-7, 1-1e-7)))
    obs_rate = y_true.mean()
    logit_obs = np.log(obs_rate / (1 - obs_rate + 1e-9))
    return float(np.mean(logit_pred) - logit_obs)


def full_metrics(name, y_true, y_score):
    y_true = np.array(y_true); y_score = np.array(y_score)
    auroc_ci, auprc_ci, brier_ci = bootstrap_metrics(y_true, y_score)
    slope, intercept = calibration_slope_intercept(y_true, y_score)
    citl = compute_citl(y_true, y_score)
    rec = {
        "set": name,
        "n": int(len(y_true)),
        "aki_rate": round(float(y_true.mean()), 4),
        "auroc": round(auroc_ci[1], 4), "auroc_lo": round(auroc_ci[0], 4), "auroc_hi": round(auroc_ci[2], 4),
        "auprc": round(auprc_ci[1], 4), "auprc_lo": round(auprc_ci[0], 4), "auprc_hi": round(auprc_ci[2], 4),
        "brier": round(brier_ci[1], 4), "brier_lo": round(brier_ci[0], 4), "brier_hi": round(brier_ci[2], 4),
        "cal_slope": round(slope, 4), "cal_intercept": round(intercept, 4), "citl": round(citl, 4),
    }
    logging.info(f"  {name}: n={len(y_true):,} | AKI={y_true.mean():.1%} | "
                 f"AUROC={auroc_ci[1]:.3f} [{auroc_ci[0]:.3f}–{auroc_ci[2]:.3f}] | "
                 f"Brier={brier_ci[1]:.4f} | CalSlope={slope:.3f} | CalInt={intercept:.3f} | CITL={citl:.3f}")
    return rec


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_roc(y_insp, score_insp_xgb, score_insp_lr,
             y_mimic, score_mimic_xgb, score_mimic_lr, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (y_i, y_m, sx_i, sx_m, sl_i, sl_m, title) in zip(
        axes,
        [(y_insp, y_mimic, score_insp_xgb, score_mimic_xgb, score_insp_lr, score_mimic_lr, "XGBoost"),
         (y_insp, y_mimic, score_insp_lr, score_mimic_lr, score_insp_xgb, score_mimic_xgb, "Logistic Regression")]
    ):
        for y, score, label, color in [
            (y_i, sx_i, f"INSPIRE (train) AUROC={roc_auc_score(y_i,sx_i):.3f}", "#1f77b4"),
            (y_m, sx_m, f"MIMIC-IV (external) AUROC={roc_auc_score(y_m,sx_m):.3f}", "#d62728"),
        ]:
            fpr, tpr, _ = roc_curve(y, score)
            ax.plot(fpr, tpr, color=color, label=label, lw=2)
        ax.plot([0,1],[0,1],"k--", lw=1)
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title(title); ax.legend(loc="lower right", fontsize=8); ax.set_xlim(0,1); ax.set_ylim(0,1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"  ROC曲线已保存: {save_path}")


def plot_calibration_comparison(y_insp, score_insp, y_mimic, score_mimic, label, save_path):
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(7, 6))
    for y, score, name, color in [
        (y_insp, score_insp, "INSPIRE (internal)", "#1f77b4"),
        (y_mimic, score_mimic, "MIMIC-IV (external)", "#d62728"),
    ]:
        frac_pos, mean_pred = calibration_curve(y, score, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name, color=color, lw=2)
    ax.plot([0,1],[0,1],"k--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Fraction Positive")
    ax.set_title(f"Calibration Curve — {label}"); ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"  校准曲线已保存: {save_path}")


def plot_subgroup_forest(subgroup_results, save_path):
    """Forest plot of AUROC by subgroup for XGBoost external (MIMIC-IV)."""
    groups = [r["subgroup"] for r in subgroup_results]
    aurocs = [r["auroc"] for r in subgroup_results]
    lo = [r["auroc_lo"] for r in subgroup_results]
    hi = [r["auroc_hi"] for r in subgroup_results]
    ns = [r["n"] for r in subgroup_results]

    fig, ax = plt.subplots(figsize=(9, max(4, len(groups) * 0.5 + 2)))
    y_pos = range(len(groups))

    for i, (g, a, l, h, n) in enumerate(zip(groups, aurocs, lo, hi, ns)):
        ax.barh(i, h - l, left=l, height=0.5, color="#d62728", alpha=0.4)
        ax.scatter(a, i, color="#d62728", zorder=5, s=60)
        ax.text(h + 0.005, i, f"{a:.3f} (n={n:,})", va="center", fontsize=8)

    ax.axvline(x=0.5, color="gray", linestyle="--", lw=1)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(groups, fontsize=9)
    ax.set_xlabel("AUROC (95% CI)")
    ax.set_title("MIMIC-IV Subgroup AUROC — XGBoost Zero-shot")
    ax.set_xlim(0.4, max(hi) + 0.08)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"  亚组森林图已保存: {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# SUBGROUP ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def subgroup_eval(df_mimic, scores, subgroups_def):
    """
    subgroups_def: list of (name, mask) tuples
    Returns list of metric dicts.
    """
    results = []
    for name, mask in subgroups_def:
        if mask.sum() < 50:
            logging.warning(f"  亚组 {name} n={mask.sum()} < 50, 跳过")
            continue
        yt = df_mimic.loc[mask, "aki"].values.astype(int)
        ys = scores[mask.values]
        if yt.sum() == 0 or yt.sum() == len(yt):
            logging.warning(f"  亚组 {name}: no events or all events, skip")
            continue
        auroc_ci, _, _ = bootstrap_metrics(yt, ys, n=500)
        results.append({
            "subgroup": name, "n": int(mask.sum()),
            "aki_rate": round(float(yt.mean()), 4),
            "auroc": round(auroc_ci[1], 4),
            "auroc_lo": round(auroc_ci[0], 4),
            "auroc_hi": round(auroc_ci[2], 4),
        })
        logging.info(f"  {name}: n={mask.sum():,} | AKI={yt.mean():.1%} | AUROC={auroc_ci[1]:.3f} [{auroc_ci[0]:.3f}–{auroc_ci[2]:.3f}]")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    logging.info("Topic 0B Step 5: MIMIC-IV 外部验证 (零样本)")

    # ── Load models ───────────────────────────────────────────────────────────
    with open(OUT_MODELS / "xgb_inspire_trained.pkl", "rb") as f:
        xgb_model = pickle.load(f)
    with open(OUT_MODELS / "logreg_inspire_trained.pkl", "rb") as f:
        lr_model = pickle.load(f)
    with open(OUT_MODELS / "logreg_scaler.pkl", "rb") as f:
        lr_scaler = pickle.load(f)
    logging.info("模型加载完成")

    # ── Load data ─────────────────────────────────────────────────────────────
    df_mimic = pd.read_parquet(OUT_PROCESSED / "mimic4_features_imputed.parquet")
    logging.info(f"MIMIC-IV: {len(df_mimic):,} 例, AKI率 {df_mimic['aki'].mean():.1%}")

    # Load INSPIRE test predictions for comparison plots
    insp_preds = pd.read_csv(OUT_METRICS / "inspire_test_predictions.csv")
    y_insp = insp_preds["aki"].values.astype(int)
    score_insp_xgb = insp_preds["xgb_score"].values
    score_insp_lr  = insp_preds["lr_score"].values

    X_mimic = df_mimic[FEATURE_COLS]
    y_mimic = df_mimic["aki"].astype(int)

    # ── Zero-shot predictions ─────────────────────────────────────────────────
    logging.info("零样本推理...")
    score_mimic_xgb = xgb_model.predict_proba(X_mimic)[:, 1]
    score_mimic_lr  = lr_model.predict_proba(lr_scaler.transform(X_mimic))[:, 1]

    # ── Primary external validation metrics ───────────────────────────────────
    logging.info("=" * 50)
    logging.info("PRIMARY: MIMIC-IV 整体验证")
    logging.info("=" * 50)
    all_results = []

    xgb_ext = full_metrics("XGBoost_external", y_mimic, score_mimic_xgb)
    lr_ext  = full_metrics("LogReg_external",  y_mimic, score_mimic_lr)
    all_results.extend([xgb_ext, lr_ext])

    # Also add internal results for comparison
    xgb_int = full_metrics("XGBoost_internal", y_insp, score_insp_xgb)
    lr_int  = full_metrics("LogReg_internal",  y_insp, score_insp_lr)
    all_results.extend([xgb_int, lr_int])

    # ── Subgroup analysis ─────────────────────────────────────────────────────
    logging.info("=" * 50)
    logging.info("SECONDARY: 亚组分析")
    logging.info("=" * 50)

    # Creatinine quartiles
    df_mimic["creat_q"] = pd.qcut(df_mimic["baseline_creat"], q=4, labels=False)

    subgroups_def = [
        # Overall
        ("Overall", pd.Series([True]*len(df_mimic), index=df_mimic.index)),
        # Age
        ("Age < 65", df_mimic["age"] < 65),
        ("Age >= 65", df_mimic["age"] >= 65),
        # Sex
        ("Female", df_mimic["sex_female"] == 1),
        ("Male",   df_mimic["sex_female"] == 0),
        # Emergency
        ("Elective", df_mimic["emergency"] == 0),
        ("Emergency", df_mimic["emergency"] == 1),
        # Surgery type
        ("Cardiac (Cat 0)", df_mimic["surgery_cat"] == 0),
        ("Vascular (Cat 1)", df_mimic["surgery_cat"] == 1),
        ("Thoracic (Cat 2)", df_mimic["surgery_cat"] == 2),
        ("Abdominal (Cat 4)", df_mimic["surgery_cat"] == 4),
        # Creatinine quartile
        ("Creat Q1 (low)", df_mimic["creat_q"] == 0),
        ("Creat Q2",        df_mimic["creat_q"] == 1),
        ("Creat Q3",        df_mimic["creat_q"] == 2),
        ("Creat Q4 (high)", df_mimic["creat_q"] == 3),
    ]

    subgroup_results = subgroup_eval(df_mimic, score_mimic_xgb, subgroups_def)

    subgroup_df = pd.DataFrame(subgroup_results)
    subgroup_path = safe_path(OUT_METRICS / "external_subgroup_results.csv")
    subgroup_df.to_csv(subgroup_path, index=False)
    logging.info(f"  亚组结果已保存: {subgroup_path}")

    # ── Save predictions ──────────────────────────────────────────────────────
    mimic_preds = df_mimic[["stay_id", "hadm_id", "subject_id", "aki"]].copy()
    mimic_preds["xgb_score"] = score_mimic_xgb
    mimic_preds["lr_score"]  = score_mimic_lr
    preds_path = safe_path(OUT_METRICS / "mimic4_predictions.csv")
    mimic_preds.to_csv(preds_path, index=False)
    logging.info(f"  MIMIC-IV预测已保存: {preds_path}")

    # ── Save combined metrics ─────────────────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    ext_path = safe_path(OUT_METRICS / "external_results.csv")
    results_df.to_csv(ext_path, index=False)
    logging.info(f"  外部验证结果已保存: {ext_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    logging.info("生成图表...")

    plot_roc(
        y_insp, score_insp_xgb, score_insp_lr,
        y_mimic.values, score_mimic_xgb, score_mimic_lr,
        safe_path(OUT_FIGURES / "roc_comparison.png")
    )

    plot_calibration_comparison(
        y_insp, score_insp_xgb,
        y_mimic.values, score_mimic_xgb,
        "XGBoost",
        safe_path(OUT_FIGURES / "calibration_xgb.png")
    )

    plot_calibration_comparison(
        y_insp, score_insp_lr,
        y_mimic.values, score_mimic_lr,
        "Logistic Regression",
        safe_path(OUT_FIGURES / "calibration_lr.png")
    )

    # Forest plot — only subgroups with n >= 50
    forest_groups = [r for r in subgroup_results if r["n"] >= 50]
    if forest_groups:
        plot_subgroup_forest(forest_groups, safe_path(OUT_FIGURES / "subgroup_forest.png"))

    # ── Summary ───────────────────────────────────────────────────────────────
    auroc_drop_xgb = xgb_int["auroc"] - xgb_ext["auroc"]
    auroc_drop_lr  = lr_int["auroc"]  - lr_ext["auroc"]
    cal_slope_ext  = xgb_ext["cal_slope"]
    citl_ext       = xgb_ext["citl"]

    logging.info("=" * 50)
    logging.info("外部验证总结")
    logging.info("=" * 50)
    logging.info(f"  XGBoost AUROC 内部→外部: {xgb_int['auroc']:.3f} → {xgb_ext['auroc']:.3f} (Δ={auroc_drop_xgb:+.3f})")
    logging.info(f"  LogReg  AUROC 内部→外部: {lr_int['auroc']:.3f} → {lr_ext['auroc']:.3f} (Δ={auroc_drop_lr:+.3f})")
    logging.info(f"  XGBoost外部校准斜率: {cal_slope_ext:.3f}")
    logging.info(f"  XGBoost CITL (外部): {citl_ext:.3f}")
    logging.info("Step 5 完成。")


if __name__ == "__main__":
    main()
