#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script: 01_inventory.py | Topic: 0B | Purpose: 队列构建与预检验证
Pre-flight checks per cross_db_validation_topics.md Section 1.3:
  1. MIMIC-IV surgical ICU subset >= 5,000 admissions
  2. Pre-op creatinine coverage >= 60% in both cohorts
  3. AKI event rate >= 8% in both cohorts
"""
import os, sys, gc, json, logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# === PATH SAFETY ===
RAW_ROOTS = [
]
WORK       = Path(__file__).resolve().parent.parent
TOPIC_DIR  = WORK
OUT_DIR    = TOPIC_DIR / "outputs"
OUT_METRICS = OUT_DIR / "metrics"
OUT_FIGS    = OUT_DIR / "figures"
OUT_LOGS    = OUT_DIR / "logs"

INSPIRE_DIR = Path(os.environ.get("INSPIRE_DIR", WORK / "data/raw/inspire/1.3"))
MIMIC4_DIR  = Path(os.environ.get("MIMIC_DIR", WORK / "data/raw/mimiciv/3.1"))

def safe_write(p):
    p = Path(p)
    for root in RAW_ROOTS:
        assert not str(p.resolve()).startswith(str(root.resolve())), \
            f"FATAL: write attempted in raw data path: {root}"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

# === LOGGING ===
OUT_LOGS.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = OUT_LOGS / f"01_inventory_{ts}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
)
logging.info(f"日志文件: {log_path}")

# ── 常量 ──────────────────────────────────────────────────────────────────────
MINS_PER_DAY   = 1440
PRE_OP_WINDOW  = 7 * MINS_PER_DAY   # 7 days in minutes
POST_OP_WINDOW = 7 * MINS_PER_DAY
CREAT_RISE_48H = 2 * MINS_PER_DAY   # 48 hours in minutes

# MIMIC-IV surgical ICU careunit names
SURGICAL_ICU_UNITS = {
    "Surgical Intensive Care Unit (SICU)",
    "Trauma SICU (TSICU)",
    "Cardiac Vascular Intensive Care Unit (CVICU)",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)",
}

MIMIC_CREATININE_ITEMID = 50912  # serum creatinine in labevents


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1: INSPIRE COHORT
# ═══════════════════════════════════════════════════════════════════════════════

def build_inspire_cohort():
    logging.info("=" * 60)
    logging.info("PART 1: INSPIRE 队列构建")
    logging.info("=" * 60)

    # ── 1.1 读取 operations ──────────────────────────────────────────────────
    logging.info("读取 operations.csv ...")
    ops = pd.read_csv(INSPIRE_DIR / "operations.csv", low_memory=False)
    ops.columns = ops.columns.str.lstrip('﻿')  # strip BOM
    n_total = len(ops)
    logging.info(f"  总手术记录: {n_total:,}")

    flowchart = {"inspire": {}}
    flowchart["inspire"]["total_surgeries"] = n_total

    # ── 1.2 成人 (age >= 18) ────────────────────────────────────────────────
    ops["age"] = pd.to_numeric(ops["age"], errors="coerce")
    ops_adult = ops[ops["age"] >= 18].copy()
    logging.info(f"  成人 (age>=18): {len(ops_adult):,}")
    flowchart["inspire"]["adult"] = len(ops_adult)

    # ── 1.3 ICU入住 (icuin_time 不为空) ─────────────────────────────────────
    ops_icu = ops_adult[ops_adult["icuin_time"].notna() &
                        (ops_adult["icuin_time"] != "")].copy()
    ops_icu["icuin_time"]  = pd.to_numeric(ops_icu["icuin_time"],  errors="coerce")
    ops_icu["opend_time"]  = pd.to_numeric(ops_icu["opend_time"],  errors="coerce")
    ops_icu["opstart_time"]= pd.to_numeric(ops_icu["opstart_time"],errors="coerce")
    ops_icu = ops_icu[ops_icu["icuin_time"].notna()].copy()
    logging.info(f"  术后ICU入住: {len(ops_icu):,}")
    flowchart["inspire"]["icu_admission"] = len(ops_icu)

    # ── 1.4 读取 labs，筛选 creatinine ──────────────────────────────────────
    logging.info("读取 labs.csv (creatinine only)...")
    creat_chunks = []
    for chunk in pd.read_csv(INSPIRE_DIR / "labs.csv", chunksize=500_000,
                             low_memory=False):
        chunk.columns = chunk.columns.str.lstrip('﻿')
        c = chunk[chunk["item_name"] == "creatinine"].copy()
        if len(c):
            creat_chunks.append(c)
    labs_creat = pd.concat(creat_chunks, ignore_index=True)
    labs_creat["chart_time"] = pd.to_numeric(labs_creat["chart_time"], errors="coerce")
    labs_creat["value"]      = pd.to_numeric(labs_creat["value"],      errors="coerce")
    labs_creat = labs_creat.dropna(subset=["chart_time","value"])
    logging.info(f"  肌酐检验记录: {len(labs_creat):,} 条 (来自 {labs_creat['subject_id'].nunique():,} 患者)")
    del creat_chunks; gc.collect()

    # ── 1.5 为每例手术计算 pre/post-op 肌酐 ─────────────────────────────────
    logging.info("计算 pre/post-op 肌酐...")
    creat_by_pt = labs_creat.groupby("subject_id")

    pre_creat, post_creat = {}, {}
    for _, row in ops_icu.iterrows():
        sid = row["subject_id"]
        op_start = row["opstart_time"]
        op_end   = row["opend_time"]
        if pd.isna(op_start) or pd.isna(op_end):
            continue
        if sid not in creat_by_pt.groups:
            continue
        pt_labs = creat_by_pt.get_group(sid)
        # pre-op: [op_start - 7d, op_start]
        pre = pt_labs[(pt_labs["chart_time"] >= op_start - PRE_OP_WINDOW) &
                      (pt_labs["chart_time"] <= op_start)]["value"]
        # post-op: [op_end, op_end + 7d]
        post = pt_labs[(pt_labs["chart_time"] >= op_end) &
                       (pt_labs["chart_time"] <= op_end + POST_OP_WINDOW)]["value"]
        if len(pre):
            pre_creat[row["op_id"]] = pre.min()   # baseline = lowest pre-op
        if len(post):
            post_creat[row["op_id"]] = post.values

    ops_icu["baseline_creat"] = ops_icu["op_id"].map(pre_creat)
    has_pre = ops_icu["baseline_creat"].notna()
    n_has_pre = has_pre.sum()
    pre_coverage = n_has_pre / len(ops_icu)
    logging.info(f"  有术前肌酐: {n_has_pre:,} / {len(ops_icu):,} ({pre_coverage:.1%})")
    flowchart["inspire"]["has_preop_creat"] = int(n_has_pre)
    flowchart["inspire"]["preop_creat_coverage"] = round(float(pre_coverage), 4)

    # ── 1.6 剔除透析患者 (creatinine > 8 mg/dL 作为代理) ────────────────────
    ops_icu_valid = ops_icu[has_pre & (ops_icu["baseline_creat"] <= 8.0)].copy()
    logging.info(f"  排除透析代理后: {len(ops_icu_valid):,}")
    flowchart["inspire"]["exclude_dialysis"] = len(ops_icu_valid)

    # ── 1.7 KDIGO AKI 判断 ──────────────────────────────────────────────────
    logging.info("计算 KDIGO AKI...")
    aki_labels = {}
    for _, row in ops_icu_valid.iterrows():
        oid = row["op_id"]
        baseline = row["baseline_creat"]
        op_end   = row["opend_time"]
        sid      = row["subject_id"]

        if oid not in post_creat or len(post_creat[oid]) == 0:
            aki_labels[oid] = np.nan
            continue

        pt_labs = creat_by_pt.get_group(sid) if sid in creat_by_pt.groups else None
        if pt_labs is None:
            aki_labels[oid] = 0
            continue

        post = pt_labs[(pt_labs["chart_time"] >= op_end) &
                       (pt_labs["chart_time"] <= op_end + POST_OP_WINDOW)]

        # KDIGO criterion 1: >= 1.5x baseline within 7 days
        crit1 = (post["value"] >= 1.5 * baseline).any()

        # KDIGO criterion 2: >= 0.3 mg/dL rise within 48h
        post_48h = post[post["chart_time"] <= op_end + CREAT_RISE_48H]
        crit2 = (post_48h["value"] - baseline >= 0.3).any() if len(post_48h) else False

        aki_labels[oid] = int(crit1 or crit2)

    ops_icu_valid["aki"] = ops_icu_valid["op_id"].map(aki_labels)
    ops_with_post = ops_icu_valid[ops_icu_valid["aki"].notna()].copy()
    n_aki = int(ops_with_post["aki"].sum())
    aki_rate = n_aki / len(ops_with_post) if len(ops_with_post) else 0

    logging.info(f"  有术后肌酐记录: {len(ops_with_post):,}")
    logging.info(f"  AKI阳性: {n_aki:,} ({aki_rate:.1%})")
    flowchart["inspire"]["final_cohort"] = len(ops_with_post)
    flowchart["inspire"]["aki_positive"] = n_aki
    flowchart["inspire"]["aki_rate"] = round(float(aki_rate), 4)

    # 保存 INSPIRE 最终队列
    out_path = safe_write(TOPIC_DIR / "data/processed/inspire_cohort.parquet")
    ops_with_post.to_parquet(out_path, index=False)
    logging.info(f"  INSPIRE队列已保存: {out_path}")

    del labs_creat; gc.collect()
    return ops_with_post, flowchart


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2: MIMIC-IV COHORT
# ═══════════════════════════════════════════════════════════════════════════════

def build_mimic4_cohort():
    logging.info("=" * 60)
    logging.info("PART 2: MIMIC-IV 队列构建")
    logging.info("=" * 60)

    flowchart = {"mimic4": {}}

    # ── 2.1 ICU入住记录 ──────────────────────────────────────────────────────
    logging.info("读取 icustays.csv.gz ...")
    icu = pd.read_csv(MIMIC4_DIR / "icu/icustays.csv.gz", compression="gzip")
    logging.info(f"  总ICU入住: {len(icu):,}")
    flowchart["mimic4"]["total_icu_stays"] = len(icu)

    # 筛选外科ICU
    icu_surg = icu[icu["first_careunit"].isin(SURGICAL_ICU_UNITS)].copy()
    icu_surg["intime"]  = pd.to_datetime(icu_surg["intime"])
    icu_surg["outtime"] = pd.to_datetime(icu_surg["outtime"])
    logging.info(f"  外科ICU入住: {len(icu_surg):,}")
    flowchart["mimic4"]["surgical_icu"] = len(icu_surg)
    del icu; gc.collect()

    # ── 2.2 仅保留有手术操作记录的入院 ──────────────────────────────────────
    logging.info("读取 procedures_icd.csv.gz ...")
    proc = pd.read_csv(MIMIC4_DIR / "hosp/procedures_icd.csv.gz", compression="gzip")
    # ICD-10-PCS 手术代码 (icd_version==10, 字母数字7位)
    proc_surg = proc[proc["icd_version"] == 10].copy()
    hadm_with_proc = set(proc_surg["hadm_id"].unique())
    icu_surg = icu_surg[icu_surg["hadm_id"].isin(hadm_with_proc)].copy()
    logging.info(f"  有手术操作的外科ICU: {len(icu_surg):,}")
    flowchart["mimic4"]["has_surgical_proc"] = len(icu_surg)
    del proc, proc_surg; gc.collect()

    # ── 2.3 患者年龄 ─────────────────────────────────────────────────────────
    logging.info("读取 patients.csv.gz ...")
    pts = pd.read_csv(MIMIC4_DIR / "hosp/patients.csv.gz", compression="gzip")
    pts = pts[["subject_id","anchor_age","anchor_year"]].copy()
    icu_surg = icu_surg.merge(pts, on="subject_id", how="left")
    icu_surg["icu_year"] = icu_surg["intime"].dt.year
    icu_surg["age_at_icu"] = icu_surg["anchor_age"] + \
                             (icu_surg["icu_year"] - icu_surg["anchor_year"])
    icu_adult = icu_surg[icu_surg["age_at_icu"] >= 18].copy()
    logging.info(f"  成人 (age>=18): {len(icu_adult):,}")
    flowchart["mimic4"]["adult"] = len(icu_adult)
    del pts; gc.collect()

    # ── 2.4 读取 admissions 获取入院时间 ─────────────────────────────────────
    logging.info("读取 admissions.csv.gz ...")
    adm = pd.read_csv(MIMIC4_DIR / "hosp/admissions.csv.gz", compression="gzip",
                      usecols=["hadm_id","admittime"])
    adm["admittime"] = pd.to_datetime(adm["admittime"])
    icu_adult = icu_adult.merge(adm, on="hadm_id", how="left")
    del adm; gc.collect()

    # ── 2.5 读取 labevents 肌酐 (itemid=50912) ───────────────────────────────
    logging.info("读取 labevents.csv.gz (creatinine only, 大文件，请稍候)...")
    creat_chunks = []
    for chunk in pd.read_csv(
        MIMIC4_DIR / "hosp/labevents.csv.gz",
        compression="gzip",
        chunksize=1_000_000,
        usecols=["subject_id","hadm_id","charttime","itemid","valuenum"],
        low_memory=False,
    ):
        c = chunk[chunk["itemid"] == MIMIC_CREATININE_ITEMID].copy()
        if len(c):
            creat_chunks.append(c)
    labs_creat = pd.concat(creat_chunks, ignore_index=True)
    labs_creat["charttime"] = pd.to_datetime(labs_creat["charttime"])
    labs_creat["valuenum"]  = pd.to_numeric(labs_creat["valuenum"], errors="coerce")
    labs_creat = labs_creat.dropna(subset=["charttime","valuenum"])
    logging.info(f"  肌酐检验记录: {len(labs_creat):,} 条 (来自 {labs_creat['subject_id'].nunique():,} 患者)")
    del creat_chunks; gc.collect()

    # ── 2.6 为每例ICU入住计算 pre/post-op 肌酐 ──────────────────────────────
    logging.info("计算 pre/post-op 肌酐...")
    creat_by_pt = labs_creat.groupby("subject_id")

    pre_creat, post_creat_flag, aki_label = {}, {}, {}
    for _, row in icu_adult.iterrows():
        sid     = row["subject_id"]
        icu_in  = row["intime"]
        if sid not in creat_by_pt.groups:
            continue
        pt_labs = creat_by_pt.get_group(sid)

        # pre-op baseline: lowest creatinine in 7 days before ICU admission
        pre = pt_labs[(pt_labs["charttime"] >= icu_in - pd.Timedelta(days=7)) &
                      (pt_labs["charttime"] <= icu_in)]["valuenum"]
        # post-op: 7 days after ICU admission
        post = pt_labs[(pt_labs["charttime"] > icu_in) &
                       (pt_labs["charttime"] <= icu_in + pd.Timedelta(days=7))]

        if len(pre):
            pre_creat[row["stay_id"]] = pre.min()
        if len(post):
            post_creat_flag[row["stay_id"]] = True

            baseline = pre.min() if len(pre) else None
            if baseline is not None:
                crit1 = (post["valuenum"] >= 1.5 * baseline).any()
                post_48h = post[post["charttime"] <= icu_in + pd.Timedelta(hours=48)]
                crit2 = (post_48h["valuenum"] - baseline >= 0.3).any() if len(post_48h) else False
                aki_label[row["stay_id"]] = int(crit1 or crit2)

    icu_adult["baseline_creat"] = icu_adult["stay_id"].map(pre_creat)
    has_pre  = icu_adult["baseline_creat"].notna()
    n_has_pre = has_pre.sum()
    pre_cov   = n_has_pre / len(icu_adult) if len(icu_adult) else 0
    logging.info(f"  有术前肌酐: {n_has_pre:,} / {len(icu_adult):,} ({pre_cov:.1%})")
    flowchart["mimic4"]["has_preop_creat"] = int(n_has_pre)
    flowchart["mimic4"]["preop_creat_coverage"] = round(float(pre_cov), 4)

    # 剔除透析代理 (baseline creatinine > 8)
    icu_valid = icu_adult[has_pre & (icu_adult["baseline_creat"] <= 8.0)].copy()
    logging.info(f"  排除透析代理后: {len(icu_valid):,}")
    flowchart["mimic4"]["exclude_dialysis"] = len(icu_valid)

    icu_valid["aki"] = icu_valid["stay_id"].map(aki_label)
    icu_with_post = icu_valid[icu_valid["aki"].notna()].copy()
    n_aki    = int(icu_with_post["aki"].sum())
    aki_rate = n_aki / len(icu_with_post) if len(icu_with_post) else 0

    logging.info(f"  有术后肌酐记录: {len(icu_with_post):,}")
    logging.info(f"  AKI阳性: {n_aki:,} ({aki_rate:.1%})")
    flowchart["mimic4"]["final_cohort"] = len(icu_with_post)
    flowchart["mimic4"]["aki_positive"] = n_aki
    flowchart["mimic4"]["aki_rate"] = round(float(aki_rate), 4)

    out_path = safe_write(TOPIC_DIR / "data/processed/mimic4_cohort.parquet")
    icu_with_post.to_parquet(out_path, index=False)
    logging.info(f"  MIMIC-IV队列已保存: {out_path}")

    del labs_creat; gc.collect()
    return icu_with_post, flowchart


# ═══════════════════════════════════════════════════════════════════════════════
# PART 3: PRE-FLIGHT CHECKS & REPORTING
# ═══════════════════════════════════════════════════════════════════════════════

def run_preflight_checks(fc_inspire, fc_mimic4):
    logging.info("=" * 60)
    logging.info("PART 3: 预检验证 (Pre-flight Checks)")
    logging.info("=" * 60)

    checks = {}

    # Check 1: MIMIC-IV surgical ICU cohort >= 5,000
    mimic_n = fc_mimic4["mimic4"]["final_cohort"]
    checks["mimic4_cohort_size"] = {
        "value": mimic_n, "threshold": 5000,
        "pass": mimic_n >= 5000,
        "msg": f"MIMIC-IV最终队列: {mimic_n:,} (阈值≥5,000)"
    }

    # Check 2: Pre-op creatinine coverage >= 60% in both
    inspire_cov = fc_inspire["inspire"]["preop_creat_coverage"]
    mimic_cov   = fc_mimic4["mimic4"]["preop_creat_coverage"]
    checks["inspire_creat_coverage"] = {
        "value": inspire_cov, "threshold": 0.60,
        "pass": inspire_cov >= 0.60,
        "msg": f"INSPIRE术前肌酐覆盖率: {inspire_cov:.1%} (阈值≥60%)"
    }
    checks["mimic4_creat_coverage"] = {
        "value": mimic_cov, "threshold": 0.60,
        "pass": mimic_cov >= 0.60,
        "msg": f"MIMIC-IV术前肌酐覆盖率: {mimic_cov:.1%} (阈值≥60%)"
    }

    # Check 3: AKI event rate >= 8% in both
    inspire_aki = fc_inspire["inspire"]["aki_rate"]
    mimic_aki   = fc_mimic4["mimic4"]["aki_rate"]
    checks["inspire_aki_rate"] = {
        "value": inspire_aki, "threshold": 0.08,
        "pass": inspire_aki >= 0.08,
        "msg": f"INSPIRE AKI率: {inspire_aki:.1%} (阈值≥8%)"
    }
    checks["mimic4_aki_rate"] = {
        "value": mimic_aki, "threshold": 0.08,
        "pass": mimic_aki >= 0.08,
        "msg": f"MIMIC-IV AKI率: {mimic_aki:.1%} (阈值≥8%)"
    }

    all_pass = all(c["pass"] for c in checks.values())

    logging.info("\n── 预检结果 ──────────────────────────────────────────────")
    for name, c in checks.items():
        status = "✅ PASS" if c["pass"] else "❌ FAIL"
        logging.info(f"  {status} | {c['msg']}")

    if all_pass:
        logging.info("\n✅ 所有预检通过 — 可以继续 Step 2 特征工程")
    else:
        logging.warning("\n❌ 存在预检失败项 — 请人工审阅后决定是否继续")

    return checks, all_pass


def save_results(fc_inspire, fc_mimic4, checks, all_pass):
    combined = {**fc_inspire, **fc_mimic4, "preflight_checks": checks,
                "all_checks_pass": all_pass}
    out = safe_write(OUT_METRICS / "preflight_results.json")
    out.write_text(json.dumps(combined, indent=2, ensure_ascii=False))
    logging.info(f"预检结果已保存: {out}")

    # 简单 CONSORT 文字流程图输出
    fig, axes = plt.subplots(1, 2, figsize=(14, 10))
    for ax, (db, fc, title) in zip(axes, [
        ("inspire", fc_inspire["inspire"], "INSPIRE (训练集)"),
        ("mimic4",  fc_mimic4["mimic4"],   "MIMIC-IV (外部验证集)")
    ]):
        keys = ["total_surgeries" if db=="inspire" else "total_icu_stays",
                "surgical_icu" if db=="mimic4" else "icu_admission",
                "adult" if db=="mimic4" else "icu_admission",
                "has_preop_creat", "exclude_dialysis", "final_cohort"]
        labels = {
            "total_surgeries": "总手术记录", "total_icu_stays": "总ICU入住",
            "icu_admission": "术后ICU入住", "surgical_icu": "外科ICU",
            "has_surgical_proc": "有手术操作",
            "adult": "成人 (age≥18)",
            "has_preop_creat": "有术前肌酐",
            "exclude_dialysis": "排除透析后",
            "final_cohort": "最终队列 (有post肌酐)",
        }
        y = 0.95
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.set_title(title, fontsize=13, fontweight="bold")
        for k in keys:
            if k in fc:
                n = fc[k]
                label = labels.get(k, k)
                color = "green" if k == "final_cohort" else "steelblue"
                ax.text(0.5, y, f"{label}\nn = {n:,}", ha="center", va="top",
                        fontsize=10, color=color,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                                  edgecolor=color, linewidth=1.2))
                if y > 0.15:
                    ax.annotate("", xy=(0.5, y-0.11), xytext=(0.5, y-0.04),
                                arrowprops=dict(arrowstyle="->", color="gray"))
                y -= 0.14
        aki_rate = fc.get("aki_rate", 0)
        aki_n    = fc.get("aki_positive", 0)
        ax.text(0.5, 0.03, f"AKI率: {aki_rate:.1%}  (n={aki_n:,})",
                ha="center", fontsize=10, color="darkred",
                bbox=dict(boxstyle="round", facecolor="mistyrose"))

    plt.suptitle("Topic 0B — 队列构建 CONSORT 流程图", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig_path = safe_write(OUT_FIGS / "cohort_flowchart.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"CONSORT流程图已保存: {fig_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.info("Topic 0B Step 1: 队列构建与预检验证")
    logging.info(f"INSPIRE路径: {INSPIRE_DIR}")
    logging.info(f"MIMIC-IV路径: {MIMIC4_DIR}")

    inspire_cohort, fc_inspire = build_inspire_cohort()
    mimic4_cohort,  fc_mimic4  = build_mimic4_cohort()
    checks, all_pass           = run_preflight_checks(fc_inspire, fc_mimic4)
    save_results(fc_inspire, fc_mimic4, checks, all_pass)

    logging.info("Step 1 完成。")
    if not all_pass:
        logging.warning("存在预检失败项，请人工审阅 outputs/metrics/preflight_results.json 后决定是否继续。")
        sys.exit(1)
