#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: 07_shap_interpretability.py | Topic: 0B | Purpose: SHAP analysis on INSPIRE-trained XGBoost
"""
import gc, logging, pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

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
OUT_FIGURES   = safe_path(WORK / "outputs/figures")
OUT_METRICS   = safe_path(WORK / "outputs/metrics")
OUT_LOGS      = safe_path(WORK / "outputs/logs")

for d in [OUT_FIGURES, OUT_METRICS, OUT_LOGS]:
    d.mkdir(parents=True, exist_ok=True)

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = OUT_LOGS / f"07_shap_{ts}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logging.info(f"Log: {log_file}")

FEATURE_COLS = [
    "age", "sex_female", "bmi", "baseline_creat",
    "preop_hb", "preop_albumin", "preop_bun", "preop_sodium", "preop_potassium",
    "emergency", "surgery_cat",
]
FEATURE_LABELS = {
    "age": "Age (years)",
    "sex_female": "Sex (female=1)",
    "bmi": "BMI (kg/m²)",
    "baseline_creat": "Pre-op Creatinine",
    "preop_hb": "Pre-op Hemoglobin",
    "preop_albumin": "Pre-op Albumin",
    "preop_bun": "Pre-op BUN",
    "preop_sodium": "Pre-op Sodium",
    "preop_potassium": "Pre-op Potassium",
    "emergency": "Emergency Surgery",
    "surgery_cat": "Surgery Category",
}


def main():
    logging.info("Topic 0B Step 7: SHAP 可解释性分析")

    # ── Load model ─────────────────────────────────────────────────────────────
    with open(OUT_MODELS / "xgb_inspire_trained.pkl", "rb") as f:
        xgb_model = pickle.load(f)

    # ── Load data ─────────────────────────────────────────────────────────────
    df_insp  = pd.read_parquet(OUT_PROCESSED / "inspire_features_imputed.parquet")
    df_mimic = pd.read_parquet(OUT_PROCESSED / "mimic4_features_imputed.parquet")

    # Use raw feature names for model predictions, pretty labels only for display
    X_insp_raw  = df_insp[FEATURE_COLS]
    X_mimic_raw = df_mimic[FEATURE_COLS]
    feat_labels = [FEATURE_LABELS[c] for c in FEATURE_COLS]

    # ── SHAP on INSPIRE via XGBoost native pred_contribs ─────────────────────
    # (avoids shap-XGBoost 3.x incompatibility with base_score string format)
    logging.info("计算 INSPIRE SHAP值 (native pred_contribs)...")
    n_shap = min(3000, len(X_insp_raw))
    X_insp_sample = X_insp_raw.sample(n=n_shap, random_state=42)
    import xgboost as xgb_lib
    dmat_insp = xgb_lib.DMatrix(X_insp_sample.values, feature_names=FEATURE_COLS)
    # pred_contribs returns shape (n, n_features+1); last col is bias
    shap_raw_insp = xgb_model.get_booster().predict(dmat_insp, pred_contribs=True)
    shap_values_insp = shap_raw_insp[:, :-1]   # drop bias term
    logging.info(f"  INSPIRE SHAP shape: {shap_values_insp.shape}")

    # ── SHAP on MIMIC-IV ──────────────────────────────────────────────────────
    logging.info("计算 MIMIC-IV SHAP值...")
    n_shap_mimic = min(3000, len(X_mimic_raw))
    X_mimic_sample = X_mimic_raw.sample(n=n_shap_mimic, random_state=42)
    dmat_mimic = xgb_lib.DMatrix(X_mimic_sample.values, feature_names=FEATURE_COLS)
    shap_raw_mimic = xgb_model.get_booster().predict(dmat_mimic, pred_contribs=True)
    shap_values_mimic = shap_raw_mimic[:, :-1]
    logging.info(f"  MIMIC-IV SHAP shape: {shap_values_mimic.shape}")

    # ── Mean |SHAP| per feature ────────────────────────────────────────────────
    mean_shap_insp  = np.abs(shap_values_insp).mean(axis=0)
    mean_shap_mimic = np.abs(shap_values_mimic).mean(axis=0)

    shap_df = pd.DataFrame({
        "feature": feat_labels,  # pretty labels, same order as FEATURE_COLS
        "mean_abs_shap_inspire": mean_shap_insp,
        "mean_abs_shap_mimic4": mean_shap_mimic,
        "inspire_rank": (-mean_shap_insp).argsort().argsort() + 1,
        "mimic4_rank": (-mean_shap_mimic).argsort().argsort() + 1,
    })
    shap_df.to_csv(safe_path(OUT_METRICS / "shap_importance.csv"), index=False)
    logging.info("SHAP重要性:")
    logging.info("\n" + shap_df.sort_values("mean_abs_shap_inspire", ascending=False).to_string(index=False))

    # ── Plot: INSPIRE beeswarm (using raw shap values array) ─────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    plt.sca(axes[0])
    shap.summary_plot(shap_values_insp,
                      X_insp_sample.values,
                      feature_names=feat_labels,
                      plot_type="dot", show=False, max_display=11)
    axes[0].set_title("INSPIRE (Training) — SHAP Values", fontsize=11)

    plt.sca(axes[1])
    shap.summary_plot(shap_values_mimic,
                      X_mimic_sample.values,
                      feature_names=feat_labels,
                      plot_type="dot", show=False, max_display=11)
    axes[1].set_title("MIMIC-IV (External) — SHAP Values", fontsize=11)

    plt.tight_layout()
    beeswarm_path = safe_path(OUT_FIGURES / "shap_beeswarm.png")
    plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"  Beeswarm图已保存: {beeswarm_path}")

    # ── Plot: Feature importance bar chart comparison ────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(feat_labels))
    sorted_idx = np.argsort(mean_shap_insp)[::-1]

    bar_w = 0.35
    ax.bar(x - bar_w/2, mean_shap_insp[sorted_idx], bar_w,
           label="INSPIRE", color="#1f77b4", alpha=0.8)
    ax.bar(x + bar_w/2, mean_shap_mimic[sorted_idx], bar_w,
           label="MIMIC-IV", color="#d62728", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([feat_labels[i] for i in sorted_idx], rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Mean |SHAP value|")
    ax.set_title("Feature Attribution: INSPIRE vs MIMIC-IV\n(XGBoost, zero-shot)", fontsize=11)
    ax.legend()
    plt.tight_layout()
    bar_path = safe_path(OUT_FIGURES / "shap_comparison_bar.png")
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"  特征重要性对比图已保存: {bar_path}")

    logging.info("Step 7 完成。")


if __name__ == "__main__":
    main()
