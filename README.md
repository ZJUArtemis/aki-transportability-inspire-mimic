# Cross-Continental Transportability and Recalibration of a Surgical ICU AKI Prediction Model

Code accompanying the study *"Cross-Continental Transportability and Recalibration
of a Surgical Intensive Care Unit Acute Kidney Injury Prediction Model: External
Validation of an INSPIRE-Trained XGBoost Model in MIMIC-IV."*

An XGBoost model for post-operative acute kidney injury (AKI, KDIGO creatinine
criteria) is **developed on INSPIRE** (Seoul National University Hospital, Korea)
and **externally validated on MIMIC-IV** (Beth Israel Deaconess Medical Center,
USA). The study quantifies the transportability gap, shows that the dominant
failure is **calibration** rather than discrimination, and demonstrates that
**logistic recalibration with as few as 300 local patients** restores calibration
without loss of discrimination.

## Key results

| Cohort | n | AUROC [95% CI] | Calibration slope |
|--------|----|----------------|-------------------|
| INSPIRE (internal) | 1,909 | 0.831 [0.810–0.852] | 0.998 |
| MIMIC-IV (external, zero-shot) | 19,344 | 0.683 [0.676–0.692] | 0.493 |
| MIMIC-IV (after logistic recalibration, n_cal=300) | — | 0.683 (unchanged) | 0.789 |

Full metrics are in `outputs/metrics/`; figures in `outputs/figures/`.

## Data availability

This repository contains **code only**. The patient-level data and all derived
patient-level intermediates are **not** redistributed, per the PhysioNet Data Use
Agreements. Obtain the source data directly from PhysioNet (credentialed access):

- INSPIRE v1.3 — https://physionet.org/content/inspire/1.3/
- MIMIC-IV v3.1 — https://physionet.org/content/mimiciv/3.1/

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python >= 3.10
pip install -r requirements.txt
```

Point the pipeline at your local PhysioNet downloads via environment variables
(defaults are repo-relative `data/raw/...`):

```bash
export INSPIRE_DIR=/path/to/inspire/1.3
export MIMIC_DIR=/path/to/mimiciv/3.1
```

All outputs are written **relative to the repository root** (`data/processed/`,
`models/`, `outputs/`). No absolute paths are hard-coded.

## Pipeline

Run the scripts in order from the repository root:

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `src/01_inventory.py` | Cohort construction + pre-flight verification (CONSORT) |
| 2 | `src/02_feature_engineering.py` | Identical 11-feature extraction + imputation for both DBs |
| 3 | `src/03_modeling.py` | XGBoost (5-fold CV) + logistic-regression baseline on INSPIRE |
| 4 | `src/05_external_validation.py` | Zero-shot external validation on MIMIC-IV (discrimination, calibration, DCA, subgroups) |
| 5 | `src/06_recalibration.py` | Logistic / isotonic recalibration on n=300 MIMIC-IV patients |
| 6 | `src/07_shap_interpretability.py` | SHAP attribution comparison across cohorts |
| 7 | `src/08_sensitivity_analyses.py` | AKI Stage 2+, 48 h window, creatinine-only sensitivity analyses |
| 8 | `src/09_publication_figures.py` | Render publication figures |

```bash
python src/01_inventory.py
python src/02_feature_engineering.py
# ... through 09
```

(Internal step "04" is folded into `03_modeling.py`; numbering is kept for parity
with the manuscript.)

## Repository layout

```
src/                Pipeline scripts (01–09)
models/             Trained model weights (XGBoost + logistic regression + scaler)
outputs/figures/    Publication figures (PNG)
outputs/metrics/    Aggregate result tables (CSV/JSON) — no patient-level rows
outputs/configs/    Best hyper-parameters
docs/               Feature definitions
```

## Citation

If you use this code, please cite the accompanying article (citation to be added
upon publication).

## License

MIT — see [LICENSE](LICENSE).
