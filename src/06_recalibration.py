#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: 06_recalibration.py | Topic: 0B | Purpose: Recalibration analysis on n=300 MIMIC-IV patients
KEY CONTRIBUTION: logistic recalibration + isotonic regression + full retraining comparison
"""
import gc, json, logging, pickle, random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
import xgboost as xgb

# === PATH SAFETY ===
RAW_ROOTS = [
]
def safe_path(p):
    resolved = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not resolved.startswith(str(root.resolve())), f"FATAL: write to raw data: {root}"
    return Path(p)

WORK          = Path(__file__).resolve().parent.parent
OUT_PROCESSED = WORK / "data/processed"
OUT_MODELS    = WORK / "models"
OUT_METRICS   = safe_path(WORK / "outputs/metrics")
OUT_FIGURES   = safe_path(WORK / "outputs/figures")
OUT_LOGS      = safe_path(WORK / "outputs/logs")

for d in [OUT_METRICS, OUT_FIGURES, OUT_LOGS]:
    d.mkdir(parents=True, exist_ok=True)

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = OUT_LOGS / f"06_recalibration_{ts}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logging.info(f"Log: {log_file}")

SEED = 42
random.seed(SEED); np.random.seed(SEED)

FEATURE_COLS = [
    "age", "sex_female", "bmi", "baseline_creat",
    "preop_hb", "preop_albumin", "preop_bun", "preop_sodium", "preop_potassium",
    "emergency", "surgery_cat",
]
N_RECAL = 300   # recalibration subset size (per spec Section 3.5)
N_BOOTSTRAP = 1000


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_brier(y_true, y_score):
    return float(np.mean((np.array(y_score) - np.array(y_true)) ** 2))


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


def bootstrap_auroc_brier(y_true, y_score, n=N_BOOTSTRAP, seed=SEED):
    rng = np.random.default_rng(seed)
    y_true = np.array(y_true); y_score = np.array(y_score)
    ns = len(y_true)
    aurocs, briers = [], []
    for _ in range(n):
        idx = rng.integers(0, ns, ns)
        yt, ys = y_true[idx], y_score[idx]
        if yt.sum() == 0 or yt.sum() == ns:
            continue
        aurocs.append(roc_auc_score(yt, ys))
        briers.append(float(np.mean((ys - yt) ** 2)))
    return np.percentile(aurocs, [2.5, 50, 97.5]), np.percentile(briers, [2.5, 50, 97.5])


def evaluate(name, y_true, y_score):
    y_true = np.array(y_true); y_score = np.array(y_score)
    auroc_ci, brier_ci = bootstrap_auroc_brier(y_true, y_score)
    slope, intercept = calibration_slope_intercept(y_true, y_score)
    rec = {
        "method": name, "n": int(len(y_true)),
        "auroc": round(auroc_ci[1], 4), "auroc_lo": round(auroc_ci[0], 4), "auroc_hi": round(auroc_ci[2], 4),
        "brier": round(brier_ci[1], 4), "brier_lo": round(brier_ci[0], 4), "brier_hi": round(brier_ci[2], 4),
        "cal_slope": round(slope, 4), "cal_intercept": round(intercept, 4),
    }
    logging.info(f"  {name}: AUROC={auroc_ci[1]:.3f} [{auroc_ci[0]:.3f}–{auroc_ci[2]:.3f}] | "
                 f"Brier={brier_ci[1]:.4f} | CalSlope={slope:.3f} | CalInt={intercept:.3f}")
    return rec


# ═══════════════════════════════════════════════════════════════════════════════
# RECALIBRATION METHODS
# ═══════════════════════════════════════════════════════════════════════════════

def logistic_recalibration(y_cal, scores_cal, scores_test):
    """Fit logistic recalibration on (y_cal, scores_cal), apply to scores_test."""
    import warnings
    logit_cal = np.log(np.clip(scores_cal, 1e-7, 1-1e-7) / (1 - np.clip(scores_cal, 1e-7, 1-1e-7)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        lr.fit(logit_cal.reshape(-1, 1), np.array(y_cal))
    logit_test = np.log(np.clip(scores_test, 1e-7, 1-1e-7) / (1 - np.clip(scores_test, 1e-7, 1-1e-7)))
    return lr.predict_proba(logit_test.reshape(-1, 1))[:, 1]


def isotonic_recalibration(y_cal, scores_cal, scores_test):
    """Fit isotonic regression on calibration set, apply to test."""
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(scores_cal, np.array(y_cal))
    return ir.predict(scores_test)


def full_retrain_xgb(df_mimic_cal, X_test_full, y_test_full, best_hp_path):
    """Retrain XGBoost from scratch on n=300 MIMIC patients."""
    with open(best_hp_path, "r") as f:
        config = json.load(f)
    hp = config["best_hp"]

    X_cal = df_mimic_cal[FEATURE_COLS]
    y_cal = df_mimic_cal["aki"].astype(int)
    scale_pos = max(1, (y_cal == 0).sum() / max(1, (y_cal == 1).sum()))

    model = xgb.XGBClassifier(
        **hp,
        scale_pos_weight=scale_pos,
        objective="binary:logistic",
        use_label_encoder=False,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(X_cal, y_cal, verbose=False)
    scores = model.predict_proba(X_test_full)[:, 1]
    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_recalibration_curves(y_test, score_dict, save_path):
    """Calibration curves for all methods on the test set."""
    from sklearn.calibration import calibration_curve
    n_methods = len(score_dict)
    colors = plt.cm.tab10(np.linspace(0, 1, n_methods))

    fig, ax = plt.subplots(figsize=(8, 7))
    for (name, scores), color in zip(score_dict.items(), colors):
        frac_pos, mean_pred = calibration_curve(y_test, scores, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name, color=color, lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect")
    ax.set_xlabel("Mean Predicted Probability", fontsize=12)
    ax.set_ylabel("Fraction Positive (Observed)", fontsize=12)
    ax.set_title("Calibration Curves: Before vs After Recalibration\n(MIMIC-IV external test)", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"  校准曲线已保存: {save_path}")


def plot_auroc_brier_comparison(results_df, save_path):
    """Bar chart comparing AUROC and Brier across methods."""
    methods = results_df["method"].tolist()
    aurocs  = results_df["auroc"].tolist()
    briers  = results_df["brier"].tolist()
    cal_slopes = results_df["cal_slope"].tolist()

    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].bar(x, aurocs, color=["#1f77b4"]+["#2ca02c"]*3+["#d62728"], alpha=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(methods, rotation=25, ha="right", fontsize=9)
    axes[0].set_ylabel("AUROC"); axes[0].set_title("AUROC (higher = better)")
    axes[0].set_ylim(0.5, 0.9)
    for i, v in enumerate(aurocs):
        axes[0].text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)

    axes[1].bar(x, briers, color=["#1f77b4"]+["#2ca02c"]*3+["#d62728"], alpha=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(methods, rotation=25, ha="right", fontsize=9)
    axes[1].set_ylabel("Brier Score"); axes[1].set_title("Brier Score (lower = better)")
    for i, v in enumerate(briers):
        axes[1].text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=8)

    axes[2].bar(x, cal_slopes, color=["#1f77b4"]+["#2ca02c"]*3+["#d62728"], alpha=0.8)
    axes[2].axhline(y=1.0, color="black", linestyle="--", lw=1.5, label="Ideal=1.0")
    axes[2].set_xticks(x); axes[2].set_xticklabels(methods, rotation=25, ha="right", fontsize=9)
    axes[2].set_ylabel("Calibration Slope"); axes[2].set_title("Calibration Slope (ideal = 1.0)")
    axes[2].legend(fontsize=8)
    for i, v in enumerate(cal_slopes):
        axes[2].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)

    plt.suptitle("Recalibration Comparison (MIMIC-IV external validation, n_cal=300)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"  比较图已保存: {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    logging.info("Topic 0B Step 6: 重校准分析 (n_cal=300 MIMIC)")

    # ── Load models and data ─────────────────────────────────────────────────
    with open(OUT_MODELS / "xgb_inspire_trained.pkl", "rb") as f:
        xgb_model = pickle.load(f)
    with open(OUT_MODELS / "logreg_inspire_trained.pkl", "rb") as f:
        lr_model = pickle.load(f)
    with open(OUT_MODELS / "logreg_scaler.pkl", "rb") as f:
        lr_scaler = pickle.load(f)

    df_mimic = pd.read_parquet(OUT_PROCESSED / "mimic4_features_imputed.parquet")
    logging.info(f"MIMIC-IV: {len(df_mimic):,} 例, AKI率 {df_mimic['aki'].mean():.1%}")

    # ── Sample n=300 calibration patients (patient-level) ────────────────────
    logging.info(f"抽取 n={N_RECAL} 重校准样本 (患者级别)...")
    # Subject-level split: take n=300 patients for calibration, rest for test
    subjects = df_mimic.groupby("subject_id")["aki"].max().reset_index()
    sids = subjects["subject_id"].values
    aki_per_sid = subjects["aki"].values

    # Select N_RECAL subjects for calibration
    n_cal_target = N_RECAL
    if len(subjects) < n_cal_target * 5:
        n_cal_target = len(subjects) // 5
        logging.warning(f"  样本量不足，调整 n_cal={n_cal_target}")

    rng = np.random.default_rng(SEED)
    # Stratified sample of subjects
    pos_sids = sids[aki_per_sid == 1]
    neg_sids = sids[aki_per_sid == 0]
    n_pos_cal = max(1, int(n_cal_target * aki_per_sid.mean()))
    n_neg_cal = n_cal_target - n_pos_cal
    cal_pos = rng.choice(pos_sids, min(n_pos_cal, len(pos_sids)), replace=False)
    cal_neg = rng.choice(neg_sids, min(n_neg_cal, len(neg_sids)), replace=False)
    cal_sids = set(cal_pos) | set(cal_neg)

    cal_mask  = df_mimic["subject_id"].isin(cal_sids)
    test_mask = ~cal_mask

    df_cal  = df_mimic[cal_mask].reset_index(drop=True)
    df_test = df_mimic[test_mask].reset_index(drop=True)

    logging.info(f"  校准集: {len(df_cal):,} 例 (AKI {df_cal['aki'].mean():.1%})")
    logging.info(f"  测试集: {len(df_test):,} 例 (AKI {df_test['aki'].mean():.1%})")

    X_cal  = df_cal[FEATURE_COLS]
    y_cal  = df_cal["aki"].astype(int)
    X_test = df_test[FEATURE_COLS]
    y_test = df_test["aki"].astype(int)

    # ── Raw predictions on calibration and test sets ──────────────────────────
    logging.info("计算原始预测分数...")
    scores_cal_xgb  = xgb_model.predict_proba(X_cal)[:, 1]
    scores_test_xgb = xgb_model.predict_proba(X_test)[:, 1]

    # ── Recalibration methods ─────────────────────────────────────────────────
    logging.info("=" * 50)
    logging.info("重校准方法比较")
    logging.info("=" * 50)
    all_results = []

    # Baseline: zero-shot (no recalibration)
    logging.info("  [0] 零样本 (无重校准):")
    r0 = evaluate("Zero-shot (baseline)", y_test.values, scores_test_xgb)
    all_results.append(r0)

    # Method 1: Logistic recalibration
    logging.info("  [1] Logistic重校准 (slope+intercept):")
    scores_logcal = logistic_recalibration(y_cal.values, scores_cal_xgb, scores_test_xgb)
    r1 = evaluate("Logistic recal", y_test.values, scores_logcal)
    all_results.append(r1)

    # Method 2: Isotonic regression
    logging.info("  [2] 等比回归重校准:")
    scores_isocal = isotonic_recalibration(y_cal.values, scores_cal_xgb, scores_test_xgb)
    r2 = evaluate("Isotonic recal", y_test.values, scores_isocal)
    all_results.append(r2)

    # Method 3: Full retraining on n=300 MIMIC patients
    logging.info("  [3] n=300全量重新训练:")
    hp_path = WORK / "outputs/configs/xgb_best_hp.json"
    scores_retrain = full_retrain_xgb(df_cal, X_test, y_test, hp_path)
    r3 = evaluate("Full retrain (n=300)", y_test.values, scores_retrain)
    all_results.append(r3)

    # ── Save results ──────────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    recal_path = safe_path(OUT_METRICS / "recalibration_results.csv")
    results_df.to_csv(recal_path, index=False)
    logging.info(f"  重校准结果已保存: {recal_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    logging.info("生成图表...")

    score_dict = {
        "Zero-shot": scores_test_xgb,
        "Logistic recal": scores_logcal,
        "Isotonic recal": scores_isocal,
        "Full retrain (n=300)": scores_retrain,
    }
    plot_recalibration_curves(y_test.values, score_dict,
                              safe_path(OUT_FIGURES / "recalibration_curves.png"))
    plot_auroc_brier_comparison(results_df,
                                safe_path(OUT_FIGURES / "recalibration_comparison.png"))

    # ── Summary ───────────────────────────────────────────────────────────────
    logging.info("=" * 50)
    logging.info("重校准总结")
    logging.info("=" * 50)
    for r in all_results:
        logging.info(f"  {r['method']:30s}: AUROC={r['auroc']:.3f} | Brier={r['brier']:.4f} | CalSlope={r['cal_slope']:.3f}")
    logging.info(f"  Brier改善 (Logistic): {r0['brier']-r1['brier']:+.4f}")
    logging.info(f"  CalSlope改善 (Logistic): {r0['cal_slope']:.3f} → {r1['cal_slope']:.3f}")
    logging.info("Step 6 完成。")


if __name__ == "__main__":
    main()
