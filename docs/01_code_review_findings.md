# 01 — Code review findings: `omaralhajjaj4-star/hcv-ML-DS-project`

This audit documents the findings of a full review of the companion
repository (six core notebooks: `cleaning.ipynb`, `eda.ipynb`,
`class_imbalance.ipynb`, `ml_models.ipynb`, `data_leakage.ipynb`,
`stats.ipynb`, plus the COM725 coursework and Power BI assets). Items are
ordered by severity.

## Blocking defects (affect scientific validity or rerunnability)

1. **`CLASS_ORDER` NameError in `cleaning.ipynb`.** The name `CLASS_ORDER`
   is used before it is defined (cell ~47), and the failure occurs *before*
   `hcv_median_imputed.csv` is written. A fresh clone therefore cannot
   regenerate the downstream data file at all. Fix: define `CLASS_ORDER` in
   the first configuration cell; re-run 23/23 cells.
2. **Partially executed notebooks shipped as authoritative.**
   `cleaning.ipynb` contains only 15/23 executed cells and
   `ml_models.ipynb` has unexecuted cells (163–165). Anyone re-running the
   notebooks gets different state than the committed outputs. Fix: Restart
   & Run All before committing; commit the freshly rendered outputs.
3. **`RESULTS.md` line 339 is corrupted text (mojibake).** A sentence in the
   results narrative is unreadable. Fix: restore from the notebook output
   that produced it and re-commit.

## Evaluation-methodology findings (the motivation for this audit repo)

4. **Pipeline-order leakage.** The published training order fits mean
   imputation, winsor limits, SMOTE and standardisation on **all 615 rows
   before** the 70/15/15 split. Synthetic SMOTE rows derived from test-half
   donors enter the training half. Re-run over 50 seeds, this order reports
   median macro-F1 (four real classes) 0.885–0.994; the corrected
   split-first order gives 0.524–0.610. See
   `results/leakage_decomposition/decomposition_summary.csv`.
5. **Single-split reporting with unknown seed.** The headline numbers come
   from one split of unstated seed. This repository's
   `seed_selection_bias.csv` shows the best of 50 seeds exceeds the
   seed-median by +0.19 to +0.33 macro-F1, so an unqualified single split
   can be optimistic or pessimistic by chance alone.
6. **No uncertainty quantification.** Point predictions only; no coverage
   guarantees. Experiment B (conformal APS) addresses this.

## Repository hygiene

7. `.gitignore` has a `*.xslx` typo (xlsx misspelled) — binary Office files
   are not actually ignored.
8. Non-code artifacts committed to the analysis repo: `token-efficient-workflow.md`,
   `.DS_Store`, `COM725/my_description.xlsx`.
9. `RESULTS.md` mixes audit outputs and prose; regenerated numbers can drift
   from the prose silently. Recommendation: generate the markdown tables from
   the CSVs (as this repository does) instead of hand-editing.

## What was verified as sound

* The leakage study notebook (`data_leakage.ipynb`) itself is correct and is
  the basis of the paired-seed protocol formalised as Algorithm 1
  (`latex/algorithm1_factor_decomposed_leakage.tex`).
* The statistics notebook (Kruskal–Wallis + Dunn, effect sizes) is
  methodologically sound; outputs under `results/` of the companion repo.
* The Egyptian-cohort exploratory analysis (`COM725/egy_hcv.ipynb`) is
  clearly separated from the UCI-cohort pipeline, which is good practice.
