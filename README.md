# INSPIRE to MIMIC-IV AKI analysis software

Code-only publication candidate prepared on 2026-10-09.

This archive contains the complete scientific reconstruction and analysis code, pinned Python environment, analysis definitions and document-generation templates. It accompanies the Scientific Reports revision of “External transportability and recalibration of a surgical ICU acute kidney injury model from INSPIRE to MIMIC-IV”. Author: Ge Gao, The First Affiliated Hospital, Zhejiang University School of Medicine.

## Included files

- `scripts/`: cohort construction, model fitting, bootstrap evaluation, repeated local adaptation, centred-age, calculated-age-at-most-90 and temporal sensitivities, descriptive selection summaries, figures/tables and independent consistency checks.
- `templates/`: manuscript-generation template, TRIPOD+AI reporting map, references and LaTeX dependencies.
- `config/analysis_design.json`: executed constants and analysis definitions; runtime definitions are in the scripts.
- `run_all.py`: runs the scientific stages in dependency order.
- `requirements.txt` and `environment.yml`: pinned environment.
- `.zenodo.json`: deposition metadata; `LICENSE`: MIT licence for the code.

## Run from authorised raw data

1. Obtain credentialed INSPIRE 1.3 and MIMIC-IV 3.1 access through PhysioNet. Respect their Data Use Agreements.
2. Keep `inspire/physionet.org/files/inspire/1.3/` and `mimic/data/physionet.org/files/mimiciv/3.1/` under a common local root.
3. Create the Python environment described by `environment.yml` or install `requirements.txt` with its Python version.
4. Set `VITALDB_ROOT` to the common local root; run `python run_all.py` from the extracted archive. This creates output directories and reconstructs the study from the original files; do not reuse caches from other database versions.
5. To compile generated documents, install TeX Live with the Scientific Reports class dependencies, longtable, caption, array, lineno, xurl, etoolbox, T1 font encoding and Latin Modern. The class and bibliography style are included in `templates/`. Compile generated `manuscript/main.tex` with pdflatex, bibtex, then pdflatex twice; compile `supplementary.tex` with pdflatex twice.

The pipeline covers 01 reconstruction; 02 model development/calibration, 1,000 bootstrap replicates and repeated local adaptation; 15 category exploration/five target splits/centred-age sensitivity; 17 baseline-availability selection; 18 centred-age evaluation; 19 careunit aggregates; 03 tables and figures; 06 independent temporal audit; 04 document generation; independent calibration and numerical consistency checks. Some stage-18 work is also called by stage 15, matching the validated release pipeline.

## Reproduction and analysis scope

This code-only ZIP is the exact DOI-target artifact. Validate it by extracting to an empty directory and executing `run_all.py` once from authorised raw inputs. A separate author-side validation receipt records the ZIP filename and SHA256, all executed script/template/font hashes, and comparisons of regenerated outputs. Receipts are kept outside this ZIP to avoid self-referential archive hashes. Stored outputs are omitted and regenerated locally. Figures use bundled Liberation Sans 2.1.5 TrueType fonts under the included SIL Open Font License. Bootstrap intervals condition on fitted models; local-sampling empirical intervals describe repeated fits, not full-pipeline uncertainty. The analysis is retrospective and not prospectively registered.

The prediction cutoffs, conservative MIMIC procedure-date linkage, asymmetric observation windows, Insertion-H exclusions and source/target age definitions are specified in code and configuration. The model is a research tool; no clinical deployment threshold or universal recalibration sample size is established.

## Restricted inputs and generated outputs

Raw source files, patient-level derived records, identifiers, split IDs, laboratory caches, fitted model files, stored results, manuscript PDFs and reviewer correspondence are absent from this archive. Authorised local execution generates restricted `data/`, `audit/` and `models/` directories. Retain those locally. MIMIC-derived model sharing must use PhysioNet under the source agreement: https://physionet.org/content/mimiciv/3.1/.

Detailed ICD-specific frequency tables generated during reconstruction are withheld from public distribution. Broad careunit, cohort-flow and subgroup aggregates use the explicitly scoped reporting policy in the manuscript; no universal small-cell suppression threshold is claimed.

## Data citations

- Lim and Lee (2024), INSPIRE 1.3, PhysioNet. https://doi.org/10.13026/46m4-f655
- Johnson et al. (2024), MIMIC-IV 3.1, PhysioNet. https://doi.org/10.13026/kpb9-mt58
- Pollard et al. (2026), PhysioNet as a global platform for biomedical research, Nature Health. https://doi.org/10.1038/s44360-026-00096-z

The source model is trained only on INSPIRE and is subject to its Korea Credentialed Health Data License 1.0.0. Target-fitted updates/refits are MIMIC-derived. Both fitted-model sets are excluded.

The code DOI is assigned by Zenodo upon publication. No DOI has been issued for this archive at preparation time.
