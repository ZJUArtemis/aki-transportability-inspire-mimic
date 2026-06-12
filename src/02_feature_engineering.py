#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: 02_feature_engineering.py | Topic: 0B | Purpose: Extract aligned feature set for INSPIRE and MIMIC-IV
"""
import os, sys, gc, json, logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# === PATH SAFETY ===
RAW_ROOTS = [
]
def safe_path(p):
    resolved = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not resolved.startswith(str(root.resolve())), \
            f"FATAL: Attempted write to raw data path: {root}"
    return Path(p)

WORK      = Path(__file__).resolve().parent.parent
INSPIRE_DIR = Path(os.environ.get("INSPIRE_DIR", WORK / "data/raw/inspire/1.3"))
MIMIC_DIR   = Path(os.environ.get("MIMIC_DIR", WORK / "data/raw/mimiciv/3.1"))

OUT_PROCESSED = safe_path(WORK / "data/processed")
OUT_METRICS   = safe_path(WORK / "outputs/metrics")
OUT_LOGS      = safe_path(WORK / "outputs/logs")
OUT_DOCS      = safe_path(WORK / "outputs")

for d in [OUT_PROCESSED, OUT_METRICS, OUT_LOGS, OUT_DOCS]:
    d.mkdir(parents=True, exist_ok=True)

# === LOGGING ===
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = OUT_LOGS / f"02_feature_engineering_{ts}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logging.info(f"Log: {log_file}")

# === CONSTANTS ===
PRE_OP_WINDOW_MIN = 7 * 24 * 60   # 7 days in minutes (INSPIRE time unit)
PRE_OP_WINDOW_SEC = 7 * 24 * 3600  # 7 days in seconds (not used, datetimes used for MIMIC)
PRE_OP_WINDOW_TD  = pd.Timedelta(days=7)

# Target lab items
INSPIRE_LAB_ITEMS = ["hb", "albumin", "bun", "sodium", "potassium"]
MIMIC_LAB_ITEMIDS = {
    "hb": 51222,       # Hemoglobin, Blood (CBC)
    "albumin": 50862,  # Albumin, Blood
    "bun": 51006,      # Urea Nitrogen, Blood
    "sodium": 50983,   # Sodium, Blood
    "potassium": 50971, # Potassium, Blood
}
MIMIC_WEIGHT_ITEMIDS  = [226512, 224639]  # Admission Weight (Kg), Daily Weight
MIMIC_HEIGHT_ITEMIDS  = [226730, 226707]  # Height (cm), Height

# Surgery category mapping (ICD-10-PCS first 2 chars → category int)
# Shared mapping for both INSPIRE and MIMIC-IV
SURGERY_CAT_MAP = {
    "02": 0,           # Cardiac (Heart and Great Vessels)
    "03": 1, "04": 1, "05": 1, "06": 1,  # Vascular (Arteries/Veins)
    "0B": 2,           # Thoracic/Respiratory
    "00": 3,           # Neurosurgical (CNS)
    "0D": 4, "0F": 4, "0W": 4,           # Abdominal/GI/HPB/General
    "0T": 5, "0U": 5, "0V": 5,           # Genitourinary
    "0P": 6, "0Q": 6, "0R": 6, "0S": 6, "0N": 6,  # Orthopedic/Bones
}
SURGERY_CAT_LABELS = {
    0: "cardiac", 1: "vascular", 2: "thoracic", 3: "neurosurgical",
    4: "abdominal", 5: "genitourinary", 6: "orthopedic", 7: "other"
}
# Priority order: lower priority = higher number
SURGERY_CAT_PRIORITY = [0, 1, 2, 3, 4, 5, 6, 7]  # cardiac highest


def map_surgery_category(pcs_code):
    """Map single ICD-10-PCS code (string) to category int."""
    if pd.isna(pcs_code) or str(pcs_code).strip() == "":
        return 7
    key = str(pcs_code).strip()[:2].upper()
    return SURGERY_CAT_MAP.get(key, 7)


def best_surgery_category(codes_series):
    """Given Series of ICD-10-PCS codes (one per row for same patient), return lowest-priority (most important) category."""
    cats = codes_series.dropna().apply(map_surgery_category)
    if len(cats) == 0:
        return 7
    return int(cats.min())  # lowest int = highest priority


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1: INSPIRE FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

def build_inspire_features():
    logging.info("=" * 60)
    logging.info("PART 1: INSPIRE 特征工程")
    logging.info("=" * 60)

    cohort = pd.read_parquet(OUT_PROCESSED / "inspire_cohort.parquet")
    logging.info(f"  队列: {len(cohort):,} 例 (AKI率 {cohort['aki'].mean():.1%})")

    # ── 1.1 基本特征 (already in cohort) ───────────────────────────────────────
    features = cohort[["op_id", "subject_id", "aki"]].copy()
    features["age"] = cohort["age"].astype(float)
    features["sex_female"] = (cohort["sex"].str.upper().str.strip() == "F").astype(float)
    features["baseline_creat"] = cohort["baseline_creat"].astype(float)
    features["emergency"] = cohort["emop"].astype(float)

    # BMI
    w = pd.to_numeric(cohort["weight"], errors="coerce")
    h = pd.to_numeric(cohort["height"], errors="coerce")
    features["bmi"] = np.where(
        (w > 0) & (h > 0),
        w / ((h / 100.0) ** 2),
        np.nan
    )

    # Surgery category
    logging.info("  计算手术类别...")
    features["surgery_cat"] = cohort["icd10_pcs"].apply(map_surgery_category).astype(float)

    # ── 1.2 读取 labs, 提取 pre-op 化验 ─────────────────────────────────────────
    logging.info("  读取 labs.csv (5项目) ...")
    target_items = set(INSPIRE_LAB_ITEMS)

    lab_chunks = []
    for chunk in pd.read_csv(INSPIRE_DIR / "labs.csv", chunksize=500_000, low_memory=False):
        chunk.columns = chunk.columns.str.lstrip("﻿")
        c = chunk[chunk["item_name"].isin(target_items)].copy()
        if len(c):
            c["chart_time"] = pd.to_numeric(c["chart_time"], errors="coerce")
            c["value"] = pd.to_numeric(c["value"], errors="coerce")
            c = c.dropna(subset=["chart_time", "value"])
            lab_chunks.append(c)
    labs = pd.concat(lab_chunks, ignore_index=True)
    logging.info(f"  目标化验记录: {len(labs):,}")
    del lab_chunks; gc.collect()

    labs_by_pt = dict(tuple(labs.groupby("subject_id")))

    # ── 1.3 为每例手术计算 pre-op 值 ─────────────────────────────────────────
    logging.info("  提取每例手术的术前化验值...")
    preop_rows = []
    for _, row in cohort.iterrows():
        sid = row["subject_id"]
        op_start = row["opstart_time"]
        rec = {"op_id": row["op_id"]}
        if pd.isna(op_start) or sid not in labs_by_pt:
            for it in INSPIRE_LAB_ITEMS:
                rec[f"preop_{it}"] = np.nan
        else:
            pt_labs = labs_by_pt[sid]
            window = pt_labs[
                (pt_labs["chart_time"] >= op_start - PRE_OP_WINDOW_MIN) &
                (pt_labs["chart_time"] <= op_start)
            ]
            for it in INSPIRE_LAB_ITEMS:
                vals = window[window["item_name"] == it]["value"].dropna()
                rec[f"preop_{it}"] = float(vals.iloc[-1]) if len(vals) else np.nan  # most recent
        preop_rows.append(rec)

    preop_df = pd.DataFrame(preop_rows)
    features = features.merge(preop_df, on="op_id", how="left")

    # ── 1.4 化验覆盖率报告 ────────────────────────────────────────────────────
    logging.info("  化验覆盖率:")
    coverage = {}
    for col in [f"preop_{it}" for it in INSPIRE_LAB_ITEMS]:
        n_valid = features[col].notna().sum()
        pct = n_valid / len(features)
        coverage[col] = round(pct, 4)
        logging.info(f"    {col}: {n_valid:,}/{len(features):,} ({pct:.1%})")
    for col in ["bmi", "age", "sex_female", "baseline_creat", "emergency", "surgery_cat"]:
        n_valid = features[col].notna().sum()
        pct = n_valid / len(features)
        logging.info(f"    {col}: {n_valid:,}/{len(features):,} ({pct:.1%})")

    # ── 1.5 保存 ─────────────────────────────────────────────────────────────
    out_path = safe_path(OUT_PROCESSED / "inspire_features.parquet")
    features.to_parquet(out_path, index=False)
    logging.info(f"  INSPIRE特征已保存: {out_path} | shape: {features.shape}")
    return features, coverage


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2: MIMIC-IV FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

def build_mimic4_features():
    logging.info("=" * 60)
    logging.info("PART 2: MIMIC-IV 特征工程")
    logging.info("=" * 60)

    cohort = pd.read_parquet(OUT_PROCESSED / "mimic4_cohort.parquet")
    logging.info(f"  队列: {len(cohort):,} 例 (AKI率 {cohort['aki'].mean():.1%})")

    features = cohort[["stay_id", "hadm_id", "subject_id", "aki"]].copy()
    features["age"] = cohort["age_at_icu"].astype(float)
    features["baseline_creat"] = cohort["baseline_creat"].astype(float)
    features["icu_intime"] = pd.to_datetime(cohort["intime"])

    # ── 2.1 Sex from patients.csv ────────────────────────────────────────────
    logging.info("  读取 patients.csv ...")
    pts = pd.read_csv(MIMIC_DIR / "hosp/patients.csv.gz", usecols=["subject_id", "gender"])
    sex_map = pts.set_index("subject_id")["gender"].to_dict()
    features["sex_female"] = features["subject_id"].map(sex_map)
    features["sex_female"] = (features["sex_female"].str.upper() == "F").astype(float)
    del pts; gc.collect()

    # ── 2.2 Emergency from admissions.csv ────────────────────────────────────
    logging.info("  读取 admissions.csv ...")
    adm = pd.read_csv(MIMIC_DIR / "hosp/admissions.csv.gz", usecols=["hadm_id", "admission_type"])
    emer_types = {"EW EMER.", "DIRECT EMER."}
    adm["emergency"] = adm["admission_type"].isin(emer_types).astype(float)
    emer_map = adm.set_index("hadm_id")["emergency"].to_dict()
    features["emergency"] = features["hadm_id"].map(emer_map)
    del adm; gc.collect()

    # ── 2.3 Surgery category from procedures_icd.csv ─────────────────────────
    logging.info("  读取 procedures_icd.csv ...")
    procs = pd.read_csv(MIMIC_DIR / "hosp/procedures_icd.csv.gz",
                        usecols=["hadm_id", "icd_code", "icd_version"])
    procs10 = procs[(procs["icd_version"] == 10) & (procs["hadm_id"].isin(cohort["hadm_id"].values))].copy()
    # Assign category per procedure
    procs10["cat"] = procs10["icd_code"].apply(map_surgery_category)
    # Per hadm_id: take best (lowest-int) category
    best_cat = procs10.groupby("hadm_id")["cat"].min().reset_index()
    best_cat.columns = ["hadm_id", "surgery_cat"]
    features = features.merge(best_cat, on="hadm_id", how="left")
    features["surgery_cat"] = features["surgery_cat"].fillna(7).astype(float)
    del procs, procs10, best_cat; gc.collect()

    # ── 2.4 Weight & Height from chartevents.csv (BMI) ───────────────────────
    logging.info("  读取 chartevents.csv.gz (weight/height, 大文件)...")
    target_ce_items = set(MIMIC_WEIGHT_ITEMIDS + MIMIC_HEIGHT_ITEMIDS)
    cohort_stay_ids = set(cohort["stay_id"].values)

    weight_data, height_data = {}, {}
    ce_rows = 0
    for chunk in pd.read_csv(
        MIMIC_DIR / "icu/chartevents.csv.gz",
        usecols=["stay_id", "itemid", "charttime", "valuenum"],
        chunksize=1_000_000,
        low_memory=False,
    ):
        c = chunk[
            chunk["stay_id"].isin(cohort_stay_ids) &
            chunk["itemid"].isin(target_ce_items) &
            chunk["valuenum"].notna()
        ]
        if len(c):
            ce_rows += len(c)
            for _, row in c.iterrows():
                sid = row["stay_id"]
                iid = row["itemid"]
                val = float(row["valuenum"])
                if iid in MIMIC_WEIGHT_ITEMIDS:
                    if sid not in weight_data:
                        weight_data[sid] = []
                    weight_data[sid].append(val)
                else:
                    if sid not in height_data:
                        height_data[sid] = []
                    height_data[sid].append(val)
        if ce_rows % 10_000 == 0 and ce_rows > 0:
            logging.info(f"    ... 已累积体重/身高记录: {ce_rows}")

    logging.info(f"  体重记录: {len(weight_data):,} 个stay_id | 身高记录: {len(height_data):,} 个stay_id")

    # Use median per stay_id (robustness)
    features["weight_kg"] = features["stay_id"].map(
        {sid: np.median(vals) for sid, vals in weight_data.items()}
    )
    features["height_cm"] = features["stay_id"].map(
        {sid: np.median(vals) for sid, vals in height_data.items()}
    )
    # Sanity bounds
    features.loc[features["weight_kg"] < 20, "weight_kg"] = np.nan
    features.loc[features["weight_kg"] > 300, "weight_kg"] = np.nan
    features.loc[features["height_cm"] < 100, "height_cm"] = np.nan
    features.loc[features["height_cm"] > 250, "height_cm"] = np.nan
    # BMI
    features["bmi"] = np.where(
        features["weight_kg"].notna() & features["height_cm"].notna(),
        features["weight_kg"] / ((features["height_cm"] / 100.0) ** 2),
        np.nan,
    )
    del weight_data, height_data; gc.collect()

    # ── 2.5 Pre-op labs from labevents.csv ───────────────────────────────────
    logging.info("  读取 labevents.csv.gz (目标化验, 大文件)...")
    target_itemids = set(MIMIC_LAB_ITEMIDS.values())
    cohort_hadm_ids = set(cohort["hadm_id"].values)
    itemid_to_feat = {v: k for k, v in MIMIC_LAB_ITEMIDS.items()}

    lab_rows_list = []
    total_lab = 0
    for chunk in pd.read_csv(
        MIMIC_DIR / "hosp/labevents.csv.gz",
        usecols=["hadm_id", "itemid", "charttime", "valuenum"],
        chunksize=1_000_000,
        low_memory=False,
    ):
        c = chunk[
            chunk["hadm_id"].isin(cohort_hadm_ids) &
            chunk["itemid"].isin(target_itemids) &
            chunk["valuenum"].notna()
        ].copy()
        if len(c):
            total_lab += len(c)
            lab_rows_list.append(c)

    logging.info(f"  筛选到化验记录: {total_lab:,}")
    labs = pd.concat(lab_rows_list, ignore_index=True)
    labs["charttime"] = pd.to_datetime(labs["charttime"])
    labs["feat"] = labs["itemid"].map(itemid_to_feat)
    del lab_rows_list; gc.collect()

    # ── 2.6 Compute pre-op values (most recent before icu intime) ────────────
    logging.info("  计算术前化验值...")
    # Merge icu_intime into labs via hadm_id
    intime_map = cohort.set_index("hadm_id")["intime"].to_dict()
    stay_map = cohort.set_index("hadm_id")["stay_id"].to_dict()
    labs["icu_intime"] = pd.to_datetime(labs["hadm_id"].map(intime_map))
    labs["stay_id"] = labs["hadm_id"].map(stay_map)

    # Filter: pre-op window [intime - 7d, intime]
    labs_pre = labs[
        (labs["charttime"] <= labs["icu_intime"]) &
        (labs["charttime"] >= labs["icu_intime"] - PRE_OP_WINDOW_TD)
    ].copy()

    # For each hadm_id + feat: take most recent value
    labs_pre_sorted = labs_pre.sort_values("charttime")
    preop_vals = labs_pre_sorted.groupby(["hadm_id", "feat"])["valuenum"].last().unstack(fill_value=np.nan)

    # Rename columns
    preop_vals.columns = [f"preop_{c}" for c in preop_vals.columns]
    preop_vals = preop_vals.reset_index()
    features = features.merge(preop_vals, on="hadm_id", how="left")
    del labs, labs_pre, labs_pre_sorted, preop_vals; gc.collect()

    # ── 2.7 Coverage report ──────────────────────────────────────────────────
    logging.info("  化验覆盖率:")
    coverage = {}
    for col in [f"preop_{it}" for it in INSPIRE_LAB_ITEMS]:
        n_valid = features[col].notna().sum() if col in features.columns else 0
        pct = n_valid / len(features)
        coverage[col] = round(pct, 4)
        logging.info(f"    {col}: {n_valid:,}/{len(features):,} ({pct:.1%})")
    for col in ["bmi", "age", "sex_female", "baseline_creat", "emergency", "surgery_cat"]:
        n_valid = features[col].notna().sum() if col in features.columns else 0
        pct = n_valid / len(features)
        logging.info(f"    {col}: {n_valid:,}/{len(features):,} ({pct:.1%})")

    # Drop helper columns
    features = features.drop(columns=["icu_intime", "weight_kg", "height_cm"], errors="ignore")

    # ── 2.8 Save ─────────────────────────────────────────────────────────────
    out_path = safe_path(OUT_PROCESSED / "mimic4_features.parquet")
    features.to_parquet(out_path, index=False)
    logging.info(f"  MIMIC-IV特征已保存: {out_path} | shape: {features.shape}")
    return features, coverage


# ═══════════════════════════════════════════════════════════════════════════════
# PART 3: ALIGN + MEDIAN IMPUTE + SAVE FEATURE DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    "age", "sex_female", "bmi", "baseline_creat",
    "preop_hb", "preop_albumin", "preop_bun", "preop_sodium", "preop_potassium",
    "emergency", "surgery_cat",
]

def impute_and_align(inspire_df, mimic_df):
    logging.info("=" * 60)
    logging.info("PART 3: 特征对齐与中位数填充")
    logging.info("=" * 60)

    # Ensure all feature columns exist in both
    for df_name, df in [("INSPIRE", inspire_df), ("MIMIC-IV", mimic_df)]:
        for col in FEATURE_COLS:
            if col not in df.columns:
                logging.warning(f"  {df_name}: 缺少特征列 {col}, 填充为 NaN")
                df[col] = np.nan

    # ── 3.1 Compute medians on INSPIRE (training) for imputation ──────────────
    impute_stats = {}
    logging.info("  基于 INSPIRE 训练集计算中位数 (不含AKI状态分层):")
    for col in FEATURE_COLS:
        median_val = inspire_df[col].median()
        impute_stats[col] = float(median_val) if not np.isnan(median_val) else 0.0
        logging.info(f"    {col}: median={impute_stats[col]:.4f}")

    # ── 3.2 Apply imputation ──────────────────────────────────────────────────
    for col in FEATURE_COLS:
        m = impute_stats[col]
        inspire_df[col] = inspire_df[col].fillna(m)
        mimic_df[col]   = mimic_df[col].fillna(m)

    # ── 3.3 Save imputed feature files ───────────────────────────────────────
    inspire_feat_path = safe_path(OUT_PROCESSED / "inspire_features_imputed.parquet")
    mimic_feat_path   = safe_path(OUT_PROCESSED / "mimic4_features_imputed.parquet")
    inspire_df.to_parquet(inspire_feat_path, index=False)
    mimic_df.to_parquet(mimic_feat_path, index=False)
    logging.info(f"  INSPIRE imputed: {inspire_feat_path}")
    logging.info(f"  MIMIC-IV imputed: {mimic_feat_path}")

    # ── 3.4 Save imputation stats JSON ───────────────────────────────────────
    stats_path = safe_path(OUT_METRICS / "imputation_medians.json")
    with open(stats_path, "w") as f:
        json.dump(impute_stats, f, indent=2)
    logging.info(f"  填充中位数已保存: {stats_path}")

    # ── 3.5 Missingness table before imputation ───────────────────────────────
    logging.info("  术前缺失率对比 (填充前):")
    miss_rows = []
    orig_insp = pd.read_parquet(OUT_PROCESSED / "inspire_features.parquet")
    orig_mimic = pd.read_parquet(OUT_PROCESSED / "mimic4_features.parquet")
    for col in FEATURE_COLS:
        insp_miss = orig_insp[col].isna().mean() if col in orig_insp.columns else 1.0
        mimic_miss = orig_mimic[col].isna().mean() if col in orig_mimic.columns else 1.0
        logging.info(f"    {col}: INSPIRE {insp_miss:.1%} | MIMIC-IV {mimic_miss:.1%}")
        miss_rows.append({
            "feature": col, "inspire_miss": round(insp_miss, 4),
            "mimic4_miss": round(mimic_miss, 4)
        })

    miss_df = pd.DataFrame(miss_rows)
    miss_path = safe_path(OUT_METRICS / "missingness_table.csv")
    miss_df.to_csv(miss_path, index=False)
    logging.info(f"  缺失率表已保存: {miss_path}")

    return impute_stats


def save_feature_definitions(impute_stats):
    """Write feature_definitions.md locking the feature set."""
    content = f"""# Feature Definitions — Topic 0B (INSPIRE → MIMIC-IV AKI)

> Locked: {datetime.now().strftime('%Y-%m-%d')}
> These definitions are fixed for all downstream modeling.

## Final Feature Set ({len(FEATURE_COLS)} predictors)

| # | Feature | INSPIRE Source | MIMIC-IV Source | Units | Pre-op Window | Notes |
|---|---------|---------------|-----------------|-------|---------------|-------|
| 1 | age | operations.age | patients.anchor_age + year offset | years | Admission | — |
| 2 | sex_female | operations.sex (F=1) | patients.gender (F=1) | binary | — | 0=M, 1=F |
| 3 | bmi | operations.weight/height | chartevents items 226512,226730 | kg/m² | Admission | Imputed if missing |
| 4 | baseline_creat | labs.creatinine (min 7d pre-op) | labevents itemid 50912 (min 7d pre-ICU) | mg/dL | 7d pre-op | KDIGO baseline |
| 5 | preop_hb | labs.hb (most recent 7d pre-op) | labevents itemid 51222 | g/dL | 7d pre-op | Hemoglobin |
| 6 | preop_albumin | labs.albumin (most recent 7d pre-op) | labevents itemid 50862 | g/dL | 7d pre-op | — |
| 7 | preop_bun | labs.bun (most recent 7d pre-op) | labevents itemid 51006 | mg/dL | 7d pre-op | Urea nitrogen |
| 8 | preop_sodium | labs.sodium (most recent 7d pre-op) | labevents itemid 50983 | mEq/L | 7d pre-op | — |
| 9 | preop_potassium | labs.potassium (most recent 7d pre-op) | labevents itemid 50971 | mEq/L | 7d pre-op | — |
| 10 | emergency | operations.emop | admissions.admission_type ∈ {{"EW EMER.","DIRECT EMER."}} | binary | — | 0=elective, 1=emergency |
| 11 | surgery_cat | operations.icd10_pcs (first 2 chars) | procedures_icd.icd_code (ICD-10, first 2 chars) | int 0–7 | — | See category map below |

## Surgery Category Map

| Code | Label | ICD-10-PCS prefixes |
|------|-------|---------------------|
| 0 | cardiac | 02 |
| 1 | vascular | 03, 04, 05, 06 |
| 2 | thoracic | 0B |
| 3 | neurosurgical | 00 |
| 4 | abdominal | 0D, 0F, 0W |
| 5 | genitourinary | 0T, 0U, 0V |
| 6 | orthopedic | 0P, 0Q, 0R, 0S, 0N |
| 7 | other | all others |

## Excluded Features

| Feature | Reason |
|---------|--------|
| ASA class | Not available in MIMIC-IV — dropped for cleanest alignment |
| Intraoperative vitals | INSPIRE only has 5-min median resolution; insufficient for both DBs |
| Urine output | Not used as feature (only for AKI label); coverage uncertain in INSPIRE pre-op |

## Outcome (Label)

- **Primary**: AKI any stage within 7 days post-op (KDIGO creatinine criterion)
  - Creatinine ≥ 1.5× baseline within 7 days, OR ≥ 0.3 mg/dL rise within 48h
- **Time-zero**: Post-op ICU admission (both cohorts)
- **Urine criterion**: NOT applied (creatinine-only KDIGO) — for cross-DB consistency

## Missing Data Handling

- Missingness reported pre-imputation (see outputs/metrics/missingness_table.csv)
- Imputation method: **median imputation using INSPIRE training set medians only**
  - INSPIRE medians applied to MIMIC-IV as well (no information leakage)
- Imputation values (INSPIRE medians):
"""
    for feat, val in impute_stats.items():
        content += f"  - {feat}: {val:.4f}\n"

    path = safe_path(OUT_DOCS / "feature_definitions.md")
    path.write_text(content, encoding="utf-8")
    logging.info(f"  特征定义已保存: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    logging.info("Topic 0B Step 2: 特征工程与对齐")
    logging.info(f"INSPIRE路径: {INSPIRE_DIR}")
    logging.info(f"MIMIC-IV路径: {MIMIC_DIR}")

    inspire_features, insp_cov = build_inspire_features()
    gc.collect()

    mimic_features, mimic_cov = build_mimic4_features()
    gc.collect()

    impute_stats = impute_and_align(inspire_features, mimic_features)
    save_feature_definitions(impute_stats)

    logging.info("=" * 60)
    logging.info("Step 2 完成。")
    logging.info(f"  INSPIRE: {len(inspire_features):,} 例, {len(FEATURE_COLS)} 特征")
    logging.info(f"  MIMIC-IV: {len(mimic_features):,} 例, {len(FEATURE_COLS)} 特征")
    logging.info(f"  输出: {OUT_PROCESSED}")


if __name__ == "__main__":
    main()
