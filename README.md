# INSPIRE to MIMIC-IV AKI analysis

Code-only publication candidate prepared on 2026-10-09.

This archive contains the complete scientific reconstruction and analysis code, pinned Python environment, analysis definitions and document-generation templates. It accompanies the Scientific Reports revision of “External transportability and recalibration of a surgical ICU acute kidney injury model from INSPIRE to MIMIC-IV”. Author: Ge Gao, The First Affiliated Hospital, Zhejiang University School of Medicine.

## Version and archive

This candidate implements manuscript v12, including independent procedure–ICU, endpoint, partition and repeated-adaptation audits and actual same-admission baseline/endpoint redefinition. Primary software v1 is published at https://doi.org/10.5281/zenodo.23257067. That immutable archive does not contain the added v12 script. Deposit this candidate as a new version of the existing Zenodo record; do not describe it as already archived under the v1 DOI. The public development repository is https://github.com/ZJUArtemis/aki-transportability-inspire-mimic.

## Inputs and environment

Obtain authorised INSPIRE 1.3 and MIMIC-IV 3.1 access. Retain `inspire/physionet.org/files/inspire/1.3` and `mimic/data/physionet.org/files/mimiciv/3.1` under a common root. Use Python 3.10 and the pinned requirements/environment. No patient data, identifier tables, fitted models or detailed ICD-frequency tables are included. Broad careunit, cohort-flow and subgroup aggregates are not subject to a universal small-cell rule.

## Reproduce

Set `VITALDB_ROOT` to the common input root and run `python run_all.py` from a new extraction of this archive. Do not copy prior laboratory caches. Local execution creates restricted `data/`, `audit/`, `models/` and logs; keep these local. Outputs are aggregate CSV/JSON in `results/` and `tables/`, PDF/PNG in `figures/`, and TeX in `manuscript/`.

Stage 01 reconstructs cohorts; 02 trains and source-calibrates models and evaluates external and local performance; 15 evaluates category updates and five target splits; 17 checks baseline selection; 18 assesses age measurement/support; 19 produces complete broad careunit aggregates; 23 independently reproduces indexing, patient splits, endpoint labels and all 1,200 original-method local fits, and genuinely recomputes same-admission baselines and endpoints; 03 generates primary figures/tables; 06 checks timing; 04 generates manuscript/supplement; final scripts independently verify calibration and reported numbers. Stage 23 also generates the prediction/outcome timeline. `config/analysis_design.json` documents executed seeds, windows and retrospective choices.

Compile main.tex with pdflatex, bibtex and pdflatex twice; supplementary.tex with pdflatex twice. TeX Live needs the included class/style and longtable, caption, array, lineno, xurl, etoolbox, T1 font encoding and Latin Modern. Figures use bundled Liberation Sans fonts under the included SIL Open Font License.

## Definitions and uncertainty

One earliest eligible encounter is retained per patient. Insertion root H is excluded in both databases. Source predictors precede anaesthesia; target predictors precede procedure-date midnight. Date linkage does not confirm clinical surgery–ICU correspondence. The strict next-day sensitivity reapplies selection and can re-index a patient. MIMIC outcomes are in (D+1 day, min(D+7 days, discharge)], ending at midnight starting D+7; INSPIRE outcomes start after operation end and end at operation start plus seven days or discharge.

Source training uses five-fold selection; separate validation fits logistic calibration and the untouched test evaluates it. Seed 42 defines source partitions; seed 43 defines the target adaptation pool/fixed test. Local seeds 1000–1099 draw stratified samples without replacement within each draw; repeated draws may overlap. All methods at n=300 use identical samples. Bootstrap seed 42001 and 1,000 resamples quantify uncertainty conditional on fitted models. Empirical 2.5th–97.5th percentiles across adaptation samples are conditional on one fixed test and are not population confidence intervals. No universal sufficient calibration sample size is recommended.

Same-admission redefinition retains original primary patient partitions and windows. It replaces baseline with the latest eligible index-admission creatinine, recomputes labels/stages and the baseline predictor, then applies the frozen source model/calibration. It is an exploratory paired sensitivity; it does not change the primary model or remove availability selection bias. Exact data rules are in the executable scripts.

## Licence and verification

Software is MIT licensed. INSPIRE-derived fitted model access is governed by the Korea Credentialed Health Data License 1.0.0; target-fitted MIMIC models require credentialed PhysioNet sharing. Authorised users regenerate these files locally. Do not upload local generated patient data, partition lists, laboratory timings or fitted models.

A complete v12 run and artifact comparisons are recorded separately by the manuscript team. Historical v9 provenance remains labelled as historical; it is not substituted for a new v12 raw run. Checksums for the upload candidate are retained outside this archive in the local audit directory.
