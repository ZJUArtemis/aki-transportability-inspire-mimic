# Feature Definitions — Topic 0B (INSPIRE → MIMIC-IV AKI)

> Locked: 2026-04-27
> These definitions are fixed for all downstream modeling.

## Final Feature Set (11 predictors)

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
| 10 | emergency | operations.emop | admissions.admission_type ∈ {"EW EMER.","DIRECT EMER."} | binary | — | 0=elective, 1=emergency |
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
  - age: 60.0000
  - sex_female: 0.0000
  - bmi: 22.8928
  - baseline_creat: 0.8000
  - preop_hb: 12.5000
  - preop_albumin: 3.9000
  - preop_bun: 16.0000
  - preop_sodium: 137.0000
  - preop_potassium: 3.6000
  - emergency: 0.0000
  - surgery_cat: 3.0000
