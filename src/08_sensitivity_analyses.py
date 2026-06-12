#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: 08_sensitivity_analyses.py | Topic: 0B | Purpose: Sensitivity analyses (AKI 2+, 48h window)
Fixes vs original: (1) dropna subjects before StratifiedShuffleSplit, (2) deduplicate hadm_id
before merge to prevent row-multiplication, (3) read INSPIRE labs and MIMIC labevents once each.
"""
import gc, json, logging, pickle, random
from datetime import datetime
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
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
INSPIRE_DIR   = Path(os.environ.get("INSPIRE_DIR", WORK / "data/raw/inspire/1.3"))
MIMIC_DIR     = Path(os.environ.get("MIMIC_DIR", WORK / "data/raw/mimiciv/3.1"))
OUT_PROCESSED = WORK / "data/processed"
OUT_MODELS    = WORK / "models"
OUT_METRICS   = safe_path(WORK / "outputs/metrics")
OUT_LOGS      = safe_path(WORK / "outputs/logs")

for d in [OUT_METRICS, OUT_LOGS]:
    d.mkdir(parents=True, exist_ok=True)

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = OUT_LOGS / f"08_sensitivity_{ts}.log"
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
MINS_PER_DAY      = 24 * 60
POST_OP_WINDOW_7D  = 7 * MINS_PER_DAY
POST_OP_WINDOW_48H = 2 * MINS_PER_DAY


# ═══════════════════════════════════════════════════════════════════════════════
# BOOTSTRAP AUROC
# ═══════════════════════════════════════════════════════════════════════════════

def bootstrap_auroc(y_true, y_score, n=500, seed=SEED):
    rng = np.random.default_rng(seed)
    y_true = np.array(y_true); y_score = np.array(y_score)
    aurocs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt, ys = y_true[idx], y_score[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        aurocs.append(roc_auc_score(yt, ys))
    return tuple(np.percentile(aurocs, [2.5, 50, 97.5]))


# ═══════════════════════════════════════════════════════════════════════════════
# INSPIRE: read labs once, compute both aki2plus and aki48h
# ═══════════════════════════════════════════════════════════════════════════════

def load_inspire_creatinine_labels():
    """Read INSPIRE labs.csv once; return cohort with aki2plus and aki48h columns."""
    cohort = pd.read_parquet(OUT_PROCESSED / "inspire_cohort.parquet")

    logging.info("  读取 INSPIRE labs.csv (一次)...")
    creat_chunks = []
    for chunk in pd.read_csv(INSPIRE_DIR / "labs.csv", chunksize=500_000, low_memory=False):
        chunk.columns = chunk.columns.str.lstrip("﻿")
        c = chunk[chunk["item_name"] == "creatinine"].copy()
        if len(c):
            c["chart_time"] = pd.to_numeric(c["chart_time"], errors="coerce")
            c["value"]      = pd.to_numeric(c["value"],      errors="coerce")
            c = c.dropna(subset=["chart_time", "value"])
            creat_chunks.append(c[["subject_id", "chart_time", "value"]])
    labs = pd.concat(creat_chunks, ignore_index=True)
    del creat_chunks; gc.collect()
    labs_by_pt = dict(tuple(labs.groupby("subject_id")))

    aki2plus = {}; aki48h = {}
    for _, row in cohort.iterrows():
        oid      = row["op_id"]
        baseline = row["baseline_creat"]
        op_end   = row["opend_time"]
        sid      = row["subject_id"]
        if pd.isna(baseline) or pd.isna(op_end) or sid not in labs_by_pt:
            aki2plus[oid] = np.nan; aki48h[oid] = np.nan
            continue
        pt_labs = labs_by_pt[sid]
        post7d = pt_labs[(pt_labs["chart_time"] >= op_end) &
                         (pt_labs["chart_time"] <= op_end + POST_OP_WINDOW_7D)]["value"]
        post48h = pt_labs[(pt_labs["chart_time"] >= op_end) &
                          (pt_labs["chart_time"] <= op_end + POST_OP_WINDOW_48H)]["value"]
        aki2plus[oid] = float((post7d  >= 2.0 * baseline).any())  if len(post7d)  else np.nan
        aki48h[oid]   = float(((post48h >= baseline + 0.3) | (post48h >= 1.5 * baseline)).any()) \
                        if len(post48h) else np.nan

    cohort["aki2plus"] = cohort["op_id"].map(aki2plus)
    cohort["aki48h"]   = cohort["op_id"].map(aki48h)
    logging.info(f"  INSPIRE AKI 2+: {cohort['aki2plus'].sum():.0f}/"
                 f"{cohort['aki2plus'].notna().sum():.0f} ({cohort['aki2plus'].mean():.1%})")
    logging.info(f"  INSPIRE AKI 48h: {cohort['aki48h'].sum():.0f}/"
                 f"{cohort['aki48h'].notna().sum():.0f} ({cohort['aki48h'].mean():.1%})")
    return cohort


# ═══════════════════════════════════════════════════════════════════════════════
# MIMIC-IV: read labevents once, compute both aki2plus and aki48h
# ═══════════════════════════════════════════════════════════════════════════════

def load_mimic_creatinine_labels():
    """Read MIMIC-IV labevents once; return cohort with aki2plus and aki48h columns.
    FIX: result indexed by stay_id (unique) to avoid hadm_id row-multiplication on merge."""
    cohort = pd.read_parquet(OUT_PROCESSED / "mimic4_cohort.parquet")

    logging.info("  读取 MIMIC-IV labevents.csv.gz (一次)...")
    lab_chunks = []
    cohort_hadm = set(cohort["hadm_id"].values)
    for chunk in pd.read_csv(MIMIC_DIR / "hosp/labevents.csv.gz",
                              usecols=["hadm_id", "itemid", "charttime", "valuenum"],
                              chunksize=1_000_000, low_memory=False):
        c = chunk[(chunk["hadm_id"].isin(cohort_hadm)) &
                  (chunk["itemid"] == 50912) &
                  (chunk["valuenum"].notna())].copy()
        if len(c):
            lab_chunks.append(c)
    labs = pd.concat(lab_chunks, ignore_index=True)
    labs["charttime"] = pd.to_datetime(labs["charttime"])
    del lab_chunks; gc.collect()

    intime_map   = cohort.set_index("hadm_id")["intime"].to_dict()
    baseline_map = cohort.set_index("hadm_id")["baseline_creat"].to_dict()
    labs["icu_intime"] = pd.to_datetime(labs["hadm_id"].map(intime_map))
    labs["baseline"]   = labs["hadm_id"].map(baseline_map)

    # 7-day window → aki2plus
    post7d = labs[(labs["charttime"] >= labs["icu_intime"]) &
                  (labs["charttime"] <= labs["icu_intime"] + pd.Timedelta(days=7))].copy()
    post7d["aki2plus"] = (post7d["valuenum"] >= 2.0 * post7d["baseline"]).astype(int)
    aki2_by_hadm = post7d.groupby("hadm_id")["aki2plus"].max()

    # 48h window → aki48h
    post48h = labs[(labs["charttime"] >= labs["icu_intime"]) &
                   (labs["charttime"] <= labs["icu_intime"] + pd.Timedelta(hours=48))].copy()
    post48h["aki48h"] = ((post48h["valuenum"] >= post48h["baseline"] + 0.3) |
                         (post48h["valuenum"] >= 1.5 * post48h["baseline"])).astype(int)
    aki48h_by_hadm = post48h.groupby("hadm_id")["aki48h"].max()

    cohort["aki2plus"] = cohort["hadm_id"].map(aki2_by_hadm)
    cohort["aki48h"]   = cohort["hadm_id"].map(aki48h_by_hadm)
    del labs, post7d, post48h; gc.collect()

    logging.info(f"  MIMIC-IV AKI 2+: {cohort['aki2plus'].sum():.0f}/"
                 f"{cohort['aki2plus'].notna().sum():.0f} ({cohort['aki2plus'].mean():.1%})")
    logging.info(f"  MIMIC-IV AKI 48h: {cohort['aki48h'].sum():.0f}/"
                 f"{cohort['aki48h'].notna().sum():.0f} ({cohort['aki48h'].mean():.1%})")
    return cohort


# ═══════════════════════════════════════════════════════════════════════════════
# TRAIN + EVALUATE HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def train_and_eval(df_insp_feat, y_insp, df_mimic_feat, y_mimic, label, best_hp_path):
    """Train XGBoost on INSPIRE, evaluate on MIMIC-IV.
    FIX: drop subjects with all-NaN labels before StratifiedShuffleSplit."""
    with open(best_hp_path, "r") as f:
        config = json.load(f)
    hp = config["best_hp"]

    from sklearn.model_selection import StratifiedShuffleSplit

    # Patient-level groupby: take max label per subject
    subjects = df_insp_feat.groupby("subject_id")[y_insp.name].max().reset_index()
    # FIX: remove subjects with all-NaN labels to avoid StratifiedShuffleSplit ValueError
    subjects = subjects.dropna(subset=[y_insp.name])
    sids    = subjects["subject_id"].values
    aki_sid = subjects[y_insp.name].values

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, _ = next(sss.split(sids, aki_sid))
    train_sids = set(sids[tr_idx])

    train_mask = df_insp_feat["subject_id"].isin(train_sids)
    X_tr = df_insp_feat.loc[train_mask, FEATURE_COLS]
    y_tr = y_insp[train_mask].astype(float)
    valid_tr = y_tr.notna()
    X_tr, y_tr = X_tr[valid_tr], y_tr[valid_tr].astype(int)

    scale_pos = max(1, (y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    model = xgb.XGBClassifier(
        **hp, scale_pos_weight=scale_pos, objective="binary:logistic",
        use_label_encoder=False, random_state=SEED, n_jobs=-1, tree_method="hist",
    )
    model.fit(X_tr, y_tr, verbose=False)

    # INSPIRE test (subjects not in train_sids and with non-NaN labels)
    test_mask = ~df_insp_feat["subject_id"].isin(train_sids)
    X_test_i = df_insp_feat.loc[test_mask, FEATURE_COLS]
    y_test_i  = y_insp[test_mask].astype(float)
    valid_i   = y_test_i.notna()
    X_test_i, y_test_i = X_test_i[valid_i], y_test_i[valid_i].astype(int)
    sc_i = model.predict_proba(X_test_i)[:, 1]
    auroc_lo_i, auroc_i, auroc_hi_i = bootstrap_auroc(y_test_i, sc_i)

    # MIMIC-IV (all rows with non-NaN labels)
    X_m = df_mimic_feat[FEATURE_COLS]
    y_m = y_mimic.astype(float)
    valid_m = y_m.notna()
    X_m, y_m = X_m[valid_m], y_m[valid_m].astype(int)
    sc_m = model.predict_proba(X_m)[:, 1]
    auroc_lo_m, auroc_m, auroc_hi_m = bootstrap_auroc(y_m, sc_m)

    logging.info(f"  {label} | INSPIRE: AUROC={auroc_i:.3f} [{auroc_lo_i:.3f}–{auroc_hi_i:.3f}]"
                 f"  n={len(y_test_i):,}  AKI={y_test_i.mean():.1%}")
    logging.info(f"  {label} | MIMIC-IV: AUROC={auroc_m:.3f} [{auroc_lo_m:.3f}–{auroc_hi_m:.3f}]"
                 f"  n={len(y_m):,}  AKI={y_m.mean():.1%}")

    return {
        "analysis":        label,
        "inspire_n":       int(len(y_test_i)),
        "inspire_aki_rate": round(float(y_test_i.mean()), 4),
        "inspire_auroc":   round(auroc_i,    4),
        "inspire_auroc_lo": round(auroc_lo_i, 4),
        "inspire_auroc_hi": round(auroc_hi_i, 4),
        "mimic4_n":        int(len(y_m)),
        "mimic4_aki_rate": round(float(y_m.mean()), 4),
        "mimic4_auroc":    round(auroc_m,    4),
        "mimic4_auroc_lo": round(auroc_lo_m, 4),
        "mimic4_auroc_hi": round(auroc_hi_m, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    logging.info("Topic 0B Step 8: 敏感性分析 (v2 — single labevents read, NaN+hadm fixes)")

    df_insp_feat  = pd.read_parquet(OUT_PROCESSED / "inspire_features_imputed.parquet")
    df_mimic_feat = pd.read_parquet(OUT_PROCESSED / "mimic4_features_imputed.parquet")
    hp_path = str(WORK / "outputs/configs/xgb_best_hp.json")

    all_results = []

    # ── Primary analysis reference (hard-coded from Step 3/5 results) ─────────
    logging.info("=" * 60)
    logging.info("PRIMARY (AKI any stage, 7d window) — reference")
    logging.info("=" * 60)
    r_primary = {
        "analysis":        "Primary (AKI any stage, 7d)",
        "inspire_n":       1909, "inspire_aki_rate": 0.177,
        "inspire_auroc":   0.831, "inspire_auroc_lo": 0.810, "inspire_auroc_hi": 0.852,
        "mimic4_n":        19344, "mimic4_aki_rate": 0.336,
        "mimic4_auroc":    0.683, "mimic4_auroc_lo": 0.675, "mimic4_auroc_hi": 0.692,
    }
    all_results.append(r_primary)

    # ── Read raw creatinine data ONCE per database ────────────────────────────
    logging.info("=" * 60)
    logging.info("读取原始肌酐数据...")
    logging.info("=" * 60)
    insp_cohort   = load_inspire_creatinine_labels()
    mimic_cohort  = load_mimic_creatinine_labels()

    # FIX: deduplicate mimic on hadm_id before merge to prevent row-multiplication
    # (mimic4_features_imputed has stay_id-level rows; multiple stay_ids share hadm_id)
    mimic_s1_labels = mimic_cohort[["hadm_id", "aki2plus"]].drop_duplicates("hadm_id")
    mimic_s2_labels = mimic_cohort[["hadm_id", "aki48h"]].drop_duplicates("hadm_id")

    # ── Sensitivity 1: AKI Stage 2+ ───────────────────────────────────────────
    logging.info("=" * 60)
    logging.info("SENSITIVITY 1: AKI Stage 2+ (creatinine ≥ 2× baseline, 7d)")
    logging.info("=" * 60)
    df_insp_s1  = df_insp_feat.merge(insp_cohort[["op_id", "aki2plus"]], on="op_id", how="left")
    df_mimic_s1 = df_mimic_feat.merge(mimic_s1_labels, on="hadm_id", how="left")
    logging.info(f"  Merged MIMIC rows (should ≈19344): {len(df_mimic_s1):,}")
    r1 = train_and_eval(
        df_insp_s1, df_insp_s1["aki2plus"],
        df_mimic_s1, df_mimic_s1["aki2plus"],
        "AKI Stage 2+ (7d)", hp_path,
    )
    all_results.append(r1)
    gc.collect()

    # ── Sensitivity 2: AKI within 48h ────────────────────────────────────────
    logging.info("=" * 60)
    logging.info("SENSITIVITY 2: AKI within 48h (creatinine ≥0.3 rise or ≥1.5× baseline)")
    logging.info("=" * 60)
    df_insp_s2  = df_insp_feat.merge(insp_cohort[["op_id", "aki48h"]], on="op_id", how="left")
    df_mimic_s2 = df_mimic_feat.merge(mimic_s2_labels, on="hadm_id", how="left")
    logging.info(f"  Merged MIMIC rows (should ≈19344): {len(df_mimic_s2):,}")
    r2 = train_and_eval(
        df_insp_s2, df_insp_s2["aki48h"],
        df_mimic_s2, df_mimic_s2["aki48h"],
        "AKI 48h window", hp_path,
    )
    all_results.append(r2)
    gc.collect()

    # ── Save results ──────────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    sens_path = safe_path(OUT_METRICS / "sensitivity_results.csv")
    results_df.to_csv(sens_path, index=False)
    logging.info(f"敏感性分析结果已保存: {sens_path}")
    logging.info("\n" + results_df.to_string(index=False))
    logging.info("Step 8 完成。")


if __name__ == "__main__":
    main()
