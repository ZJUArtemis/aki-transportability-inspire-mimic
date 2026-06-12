#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: 03_modeling.py | Topic: 0B | Purpose: XGBoost + Logistic Regression training on INSPIRE with 5-fold CV HP tuning
"""
import os, sys, gc, json, logging, random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import pickle

# === PATH SAFETY ===
RAW_ROOTS = [
]
def safe_path(p):
    resolved = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not resolved.startswith(str(root.resolve())), f"FATAL: write to raw data: {root}"
    return Path(p)

WORK    = Path(__file__).resolve().parent.parent
OUT_PROCESSED = WORK / "data/processed"
OUT_MODELS    = safe_path(WORK / "models")
OUT_METRICS   = safe_path(WORK / "outputs/metrics")
OUT_CONFIGS   = safe_path(WORK / "outputs/configs")
OUT_LOGS      = safe_path(WORK / "outputs/logs")

for d in [OUT_MODELS, OUT_METRICS, OUT_CONFIGS, OUT_LOGS]:
    d.mkdir(parents=True, exist_ok=True)

# === LOGGING ===
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = OUT_LOGS / f"03_modeling_{ts}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logging.info(f"Log: {log_file}")

# === REPRODUCIBILITY ===
SEED = 42
random.seed(SEED); np.random.seed(SEED)

# === FEATURE COLUMNS ===
FEATURE_COLS = [
    "age", "sex_female", "bmi", "baseline_creat",
    "preop_hb", "preop_albumin", "preop_bun", "preop_sodium", "preop_potassium",
    "emergency", "surgery_cat",
]

# ═══════════════════════════════════════════════════════════════════════════════
# DATA SPLIT
# ═══════════════════════════════════════════════════════════════════════════════

def make_split(df, seed=SEED):
    """Patient-level 70/15/15 stratified split. Returns (train_idx, val_idx, test_idx)."""
    subjects = df.groupby("subject_id")["aki"].max().reset_index()
    sids = subjects["subject_id"].values
    aki_per_sid = subjects["aki"].values

    # 70% train
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_sids_idx, rest_sids_idx = next(sss1.split(sids, aki_per_sid))
    train_sids = set(sids[train_sids_idx])

    # Split remaining 30% into 15/15 (50/50 of rest)
    rest_sids = sids[rest_sids_idx]
    rest_aki  = aki_per_sid[rest_sids_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_sids_idx, test_sids_idx = next(sss2.split(rest_sids, rest_aki))
    val_sids  = set(rest_sids[val_sids_idx])
    test_sids = set(rest_sids[test_sids_idx])

    train_mask = df["subject_id"].isin(train_sids)
    val_mask   = df["subject_id"].isin(val_sids)
    test_mask  = df["subject_id"].isin(test_sids)

    logging.info(f"  Train: {train_mask.sum():,} ops ({df[train_mask]['aki'].mean():.1%} AKI) "
                 f"from {len(train_sids):,} subjects")
    logging.info(f"  Val:   {val_mask.sum():,} ops ({df[val_mask]['aki'].mean():.1%} AKI) "
                 f"from {len(val_sids):,} subjects")
    logging.info(f"  Test:  {test_mask.sum():,} ops ({df[test_mask]['aki'].mean():.1%} AKI) "
                 f"from {len(test_sids):,} subjects")

    return train_mask, val_mask, test_mask


# ═══════════════════════════════════════════════════════════════════════════════
# XGBOOST: 5-FOLD CV HYPERPARAMETER TUNING
# ═══════════════════════════════════════════════════════════════════════════════

# HP grid
XGB_GRID = [
    {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
    {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
    {"n_estimators": 500, "max_depth": 4, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.7, "min_child_weight": 5},
    {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.03, "subsample": 0.7, "colsample_bytree": 0.8, "min_child_weight": 3},
    {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.10, "subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 10},
]

def xgb_cv_tune(X_train, y_train, subject_ids_train):
    """5-fold patient-level CV to select best XGB hyperparameters."""
    logging.info("  XGBoost 5折CV超参数调优...")

    # Subject-level stratified 5-fold
    unique_sids = subject_ids_train.unique()
    sid_aki = pd.Series(y_train.values, index=subject_ids_train.values).groupby(level=0).max()
    sid_aki = sid_aki.loc[unique_sids]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()

    best_auroc = -1
    best_hp = None
    results = []

    for i, hp in enumerate(XGB_GRID):
        fold_aurocs = []
        for fold_idx, (train_sid_idx, val_sid_idx) in enumerate(skf.split(unique_sids, sid_aki)):
            train_sids = set(unique_sids[train_sid_idx])
            val_sids   = set(unique_sids[val_sid_idx])

            fold_train = subject_ids_train.isin(train_sids)
            fold_val   = subject_ids_train.isin(val_sids)

            Xtr, ytr = X_train[fold_train], y_train[fold_train]
            Xvl, yvl = X_train[fold_val],   y_train[fold_val]

            model = xgb.XGBClassifier(
                **hp,
                scale_pos_weight=scale_pos,
                objective="binary:logistic",
                eval_metric="logloss",
                use_label_encoder=False,
                random_state=SEED,
                n_jobs=-1,
                tree_method="hist",
            )
            model.fit(Xtr, ytr, eval_set=[(Xvl, yvl)], verbose=False)
            pred = model.predict_proba(Xvl)[:, 1]
            auroc = roc_auc_score(yvl, pred)
            fold_aurocs.append(auroc)

        mean_auroc = np.mean(fold_aurocs)
        std_auroc  = np.std(fold_aurocs)
        results.append({"hp_idx": i, "mean_auroc": mean_auroc, "std_auroc": std_auroc, **hp})
        logging.info(f"  HP-{i}: AUROC={mean_auroc:.4f}±{std_auroc:.4f} | {hp}")

        if mean_auroc > best_auroc:
            best_auroc = mean_auroc
            best_hp = hp

    cv_df = pd.DataFrame(results)
    cv_df.to_csv(safe_path(OUT_METRICS / "xgb_cv_results.csv"), index=False)
    logging.info(f"  最佳HP: {best_hp} (AUROC={best_auroc:.4f})")
    return best_hp, cv_df


def train_xgb(X_train, y_train, X_val, y_val, hp):
    """Train final XGBoost on train+val with best HP."""
    logging.info("  训练最终XGBoost模型 (train+val)...")
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()

    model = xgb.XGBClassifier(
        **hp,
        scale_pos_weight=scale_pos,
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    # Combine train + val for final training
    X_full = pd.concat([X_train, X_val], ignore_index=True)
    y_full = pd.concat([y_train, y_val], ignore_index=True)
    model.fit(X_full, y_full, verbose=False)
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# LOGISTIC REGRESSION
# ═══════════════════════════════════════════════════════════════════════════════

def train_logreg(X_train, y_train, X_val, y_val):
    """Train Elastic Net Logistic Regression with 5-fold CV for C tuning."""
    logging.info("  训练Logistic Regression (elastic net)...")
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)

    best_c, best_auroc = 0.1, -1
    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        lr = LogisticRegression(
            C=C, penalty="elasticnet", solver="saga", l1_ratio=0.5,
            class_weight="balanced", max_iter=1000, random_state=SEED
        )
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        fold_aurocs = []
        for tr_idx, vl_idx in skf.split(X_train_sc, y_train):
            lr.fit(X_train_sc[tr_idx], y_train.iloc[tr_idx])
            pred = lr.predict_proba(X_train_sc[vl_idx])[:, 1]
            fold_aurocs.append(roc_auc_score(y_train.iloc[vl_idx], pred))
        mean_a = np.mean(fold_aurocs)
        logging.info(f"  LR C={C}: CV AUROC={mean_a:.4f}")
        if mean_a > best_auroc:
            best_auroc = mean_a
            best_c = C

    logging.info(f"  最佳C={best_c}")
    X_full_sc = scaler.fit_transform(pd.concat([X_train, X_val], ignore_index=True))
    y_full = pd.concat([y_train, y_val], ignore_index=True)
    lr_final = LogisticRegression(
        C=best_c, penalty="elasticnet", solver="saga", l1_ratio=0.5,
        class_weight="balanced", max_iter=2000, random_state=SEED
    )
    lr_final.fit(X_full_sc, y_full)
    return lr_final, scaler


# ═══════════════════════════════════════════════════════════════════════════════
# BOOTSTRAP METRICS
# ═══════════════════════════════════════════════════════════════════════════════

from sklearn.metrics import average_precision_score
from sklearn.calibration import calibration_curve

def bootstrap_auroc_auprc(y_true, y_score, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    aurocs, auprcs = [], []
    n_samples = len(y_true)
    y_true_arr = np.array(y_true)
    y_score_arr = np.array(y_score)
    for _ in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        yt, ys = y_true_arr[idx], y_score_arr[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        aurocs.append(roc_auc_score(yt, ys))
        auprcs.append(average_precision_score(yt, ys))
    return (
        np.percentile(aurocs, [2.5, 50, 97.5]),
        np.percentile(auprcs, [2.5, 50, 97.5]),
    )


def compute_brier(y_true, y_score):
    y_true, y_score = np.array(y_true), np.array(y_score)
    return float(np.mean((y_score - y_true) ** 2))


def compute_calibration_slope(y_true, y_score):
    """Logistic calibration slope and intercept."""
    from sklearn.linear_model import LogisticRegression as LR
    import warnings
    y_true = np.array(y_true).astype(float)
    logit_scores = np.log(y_score / (1 - y_score + 1e-9) + 1e-9)
    X = logit_scores.reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cal_lr = LR(penalty=None, solver="lbfgs", max_iter=1000)
        cal_lr.fit(X, y_true)
    return float(cal_lr.coef_[0][0]), float(cal_lr.intercept_[0])


def evaluate_model(name, model, X, y, scaler=None):
    """Evaluate model, return metrics dict."""
    if scaler is not None:
        X_sc = scaler.transform(X)
        scores = model.predict_proba(X_sc)[:, 1]
    else:
        scores = model.predict_proba(X)[:, 1]

    auroc_ci, auprc_ci = bootstrap_auroc_auprc(y, scores)
    brier = compute_brier(y, scores)
    slope, intercept = compute_calibration_slope(np.array(y), np.clip(scores, 1e-6, 1-1e-6))
    citl = float(np.mean(np.log(scores / (1 - scores + 1e-9) + 1e-9)) - np.log(y.mean() / (1 - y.mean() + 1e-9)))

    metrics = {
        "model": name,
        "n": int(len(y)),
        "aki_rate": round(float(y.mean()), 4),
        "auroc": round(auroc_ci[1], 4),
        "auroc_lo": round(auroc_ci[0], 4),
        "auroc_hi": round(auroc_ci[2], 4),
        "auprc": round(auprc_ci[1], 4),
        "auprc_lo": round(auprc_ci[0], 4),
        "auprc_hi": round(auprc_ci[2], 4),
        "brier": round(brier, 4),
        "cal_slope": round(slope, 4),
        "cal_intercept": round(intercept, 4),
        "citl": round(citl, 4),
    }
    logging.info(f"  {name}: AUROC={auroc_ci[1]:.3f} [{auroc_ci[0]:.3f}–{auroc_ci[2]:.3f}] | "
                 f"AUPRC={auprc_ci[1]:.3f} | Brier={brier:.4f} | "
                 f"CalSlope={slope:.3f} | CalInt={intercept:.3f}")
    return metrics, scores


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    logging.info("Topic 0B Step 3: 模型训练")

    # ── Load data ─────────────────────────────────────────────────────────────
    df = pd.read_parquet(OUT_PROCESSED / "inspire_features_imputed.parquet")
    logging.info(f"INSPIRE: {len(df):,} 例, AKI率 {df['aki'].mean():.1%}")

    # ── Patient-level 70/15/15 split ──────────────────────────────────────────
    logging.info("患者级别 70/15/15 划分...")
    train_mask, val_mask, test_mask = make_split(df)

    df_train = df[train_mask].reset_index(drop=True)
    df_val   = df[val_mask].reset_index(drop=True)
    df_test  = df[test_mask].reset_index(drop=True)

    X_train = df_train[FEATURE_COLS]
    y_train = df_train["aki"].astype(int)
    X_val   = df_val[FEATURE_COLS]
    y_val   = df_val["aki"].astype(int)
    X_test  = df_test[FEATURE_COLS]
    y_test  = df_test["aki"].astype(int)

    # Save test set indices for internal validation script
    df_test[["op_id", "subject_id", "aki"]].to_csv(
        safe_path(OUT_METRICS / "inspire_test_ids.csv"), index=False
    )

    # ── XGBoost: 5-fold CV HP tuning ─────────────────────────────────────────
    logging.info("=" * 50)
    logging.info("XGBoost 训练")
    logging.info("=" * 50)
    best_hp, cv_df = xgb_cv_tune(X_train, y_train, df_train["subject_id"])

    xgb_model = train_xgb(X_train, y_train, X_val, y_val, best_hp)

    # Save XGBoost model
    xgb_path = safe_path(OUT_MODELS / "xgb_inspire_trained.pkl")
    with open(xgb_path, "wb") as f:
        pickle.dump(xgb_model, f)
    logging.info(f"XGBoost模型已保存: {xgb_path}")

    # Save HP config
    hp_config = {"best_hp": best_hp, "seed": SEED, "feature_cols": FEATURE_COLS}
    with open(safe_path(OUT_CONFIGS / "xgb_best_hp.json"), "w") as f:
        json.dump(hp_config, f, indent=2)

    # ── Logistic Regression ───────────────────────────────────────────────────
    logging.info("=" * 50)
    logging.info("Logistic Regression 训练")
    logging.info("=" * 50)
    lr_model, lr_scaler = train_logreg(X_train, y_train, X_val, y_val)

    lr_path = safe_path(OUT_MODELS / "logreg_inspire_trained.pkl")
    scaler_path = safe_path(OUT_MODELS / "logreg_scaler.pkl")
    with open(lr_path, "wb") as f:
        pickle.dump(lr_model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(lr_scaler, f)
    logging.info(f"LogReg模型已保存: {lr_path}")

    # ── Internal validation on INSPIRE held-out test set ─────────────────────
    logging.info("=" * 50)
    logging.info("INSPIRE 测试集评估 (n={})".format(len(X_test)))
    logging.info("=" * 50)

    all_metrics = []
    xgb_metrics, xgb_scores = evaluate_model("XGBoost_test", xgb_model, X_test, y_test)
    lr_metrics, lr_scores   = evaluate_model("LogReg_test",  lr_model,  X_test, y_test, scaler=lr_scaler)
    all_metrics.extend([xgb_metrics, lr_metrics])

    # Also evaluate on val set for calibration monitoring
    xgb_val_metrics, _ = evaluate_model("XGBoost_val", xgb_model, X_val, y_val)
    lr_val_metrics, _  = evaluate_model("LogReg_val",  lr_model,  X_val, y_val, scaler=lr_scaler)
    all_metrics.extend([xgb_val_metrics, lr_val_metrics])

    # Save predictions for calibration plots
    test_preds = df_test[["op_id", "subject_id", "aki"]].copy()
    test_preds["xgb_score"] = xgb_scores
    test_preds["lr_score"]  = lr_scores
    test_preds.to_csv(safe_path(OUT_METRICS / "inspire_test_predictions.csv"), index=False)

    # Save internal results
    results_df = pd.DataFrame(all_metrics)
    results_df.to_csv(safe_path(OUT_METRICS / "internal_results.csv"), index=False)
    logging.info(f"内部验证结果已保存: {OUT_METRICS}/internal_results.csv")

    logging.info("=" * 50)
    logging.info("Step 3 完成。")
    logging.info(f"  XGBoost AUROC (test): {xgb_metrics['auroc']:.4f} [{xgb_metrics['auroc_lo']:.4f}–{xgb_metrics['auroc_hi']:.4f}]")
    logging.info(f"  LogReg AUROC  (test): {lr_metrics['auroc']:.4f} [{lr_metrics['auroc_lo']:.4f}–{lr_metrics['auroc_hi']:.4f}]")


if __name__ == "__main__":
    main()
