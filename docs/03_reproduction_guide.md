# 03 — Reproduction guide

## Environment

* Python 3.12 (anything >= 3.10 works)
* `pip install -r requirements.txt`
  (pandas, numpy, scipy, scikit-learn, imbalanced-learn, matplotlib)
* Optional: `pip install playwright && playwright install chromium` for
  Figure 1.

## Experiment A — factor-decomposed leakage ablation

```bash
python experiments/exp_leakage_decomposition.py
```

* Self-contained: reads `data/hcvdat0.csv`, writes
  `results/leakage_decomposition/` (5 CSVs + 1 figure).
* Runtime: ~4 minutes single-core (50 seeds x 6 arms x 4 models; the models
  are intentionally at default settings to mirror the published pipeline).
* Protocol: stratified 70/15/15 split per seed (validation half unused),
  seeds 0–49; SMOTE k = 4 with fallback if a minority class is too small;
  metrics = accuracy, macro-F1 over 5 classes, macro-F1 over the 4 real
  classes (suspect donors excluded), balanced accuracy.
* Statistics: paired-by-seed deltas vs the corrected arm; median and
  2.5/97.5 percentile intervals; two-sided Wilcoxon signed-rank
  (`zero_method="zsplit"`).
* Crosscheck: compares the re-run published/corrected arms against
  `das_reanalysis_50_seeds.csv` (the audit's earlier independent reanalysis).
  Committed outputs agree within |diff| <= 0.0098 on every
  (version, model, metric) cell.

### Expected output check

After re-running, `decomposition_deltas.csv` should show, for
`Variant = le_smote_full`, paired delta medians of roughly +0.28 (LR),
+0.44 (DT), +0.39 (RF), +0.38 (SVM) on `Macro F1 (4 real classes)`, with
Wilcoxon p = 1.8e-15; and |delta medians| ~ 0 for `le_impute`, `le_winsor`,
`le_scale`, `le_mild_all` with p >= 0.13.

## Experiment A2 (P1a) — four-factor ablation, direct isolation

```bash
python experiments/exp_p1a_factor_ablation.py          # all 50 seeds + finalize
# or, in constrained environments (sandboxed shells kill long processes):
python experiments/exp_p1a_factor_ablation.py 0 9      # chunk 1 of 5 (~2.5 min)
python experiments/exp_p1a_factor_ablation.py 10 19    # ... repeat ...
python experiments/exp_p1a_factor_ablation.py finalize # merge chunks + stats
```

* Self-contained: reads `data/hcvdat0.csv`, writes the `p1a_*` files and
  `p1a_ablation_figure.png` into `results/leakage_decomposition/`.
  Chunked runs leave intermediate `p1a_raw_part_<a>_<b>.csv` files that
  `finalize` merges and deletes-by-ignores (delete them by hand once the
  merged file is verified).
* Runtime: ~12 minutes single-core (11 arms x 50 seeds x 4 models).
* Arms — family A (add-one-in; test set = the same real patients as the
  corrected arm in every variant, so deltas are exactly paired):
  `corrected`, `add_impute`, `add_winsor`, `add_scale`, `add_smote`
  (SMOTE fit on the train+test pool, ALL synthetic rows placed in train —
  the test-side channel stays closed), `add_mild3` (the three mild leaks
  jointly = published order minus SMOTE).
  Family B (published-order family; the balanced test split keeps synthetic
  rows, as in the published study): `pub_all` (faithful published order),
  `pub_fixed` (same pipeline with the real-row split pre-assigned and
  synthetic rows split 70/15/15 per class — the pairing anchor),
  `pub_no_impute`, `pub_no_winsor`, `pub_no_scale` (leave-one-out: exactly
  one mild step returned to train-only fitting).
* Statistics: family A deltas paired vs `corrected`; family B deltas paired
  vs `pub_fixed`; median, 2.5/97.5 percentiles, two-sided Wilcoxon
  (`zero_method="zsplit"`). The SMOTE leave-one-out contrast
  (`pub_all` minus `add_mild3`) is reported descriptively without a p-value
  because the two arms use different test sets by design.
* Built-in checks:
  * `p1a_determinism_anchor.csv` — `pub_all` must reproduce Experiment A's
    `le_smote_full` arm. Procedure is bit-identical per seed (verified
    in-process); medians agree within |diff| <= 0.75 accuracy points and
    0.008 macro-F1 (decision tree drifts slightly across BLAS reduction
    orders; RF/SVM agree to 6 decimals). Tolerances: 1.0 pp / 0.01 F1.
  * `p1a_machinery_consistency.csv` — family-B `pub_fixed` vs family-A
    `add_mild3` (same SMOTE-clean pipeline, different test-set policies)
    quantifies the test-side channel; |diff| = 0.24–0.41 macro-F1.

### Expected output check (P1a)

`p1a_factor_contribution_table.csv` (macro F1, 4 real classes) should show
add-one-in delta medians of 0.000 for the three mild factors (p >= 0.08)
and +0.078 / +0.245 / +0.350 / +0.335 (LR / DT / RF / SVM) for SMOTE
(p = 4.0e-7 … 8.9e-15); leave-one-out deltas of at most ±0.004 for every
mild factor (all n.s.).

## Experiment B — split-conformal prediction sets (APS)

```bash
mkdir -p results/oof
# copy the 15 archived tables oof_{four_classes,three_disease_stages,
# healthy_vs_sick}_seed{42,7,123,2024,31415}.csv.gz from the companion
# repository (omaralhajjaj4-star/hcv-ML-DS-project, results/ folder)
python experiments/exp_conformal_aps.py
```

* Consumes patient-level out-of-fold probabilities (mean over the 10
  repeated-CV folds), 3 models x 2 arms (No correction / Class weights).
* Split-conformal: 20 stratified calibration/evaluation half-splits per
  (seed, model, arm); randomized-APS nonconformity; q-hat at
  ceil((n+1)(1-alpha))/n.
* Runtime: ~1 minute (no model retraining).
* Outputs: `aps_per_split.csv` (~1.2 MB), `aps_per_seed.csv`,
  `aps_summary.csv`, `aps_per_class_raw.csv`, `aps_per_class_summary.csv`,
  plus three figures. The committed files cover the three summary levels;
  the two large raw files regenerate in under a minute.

### Expected output check

`aps_summary.csv`, arm = No correction, outcome = four_classes:
coverage mean 0.951 / 0.901 / 0.799 and mean set size 1.25 / 1.11 / 0.93 at
alpha = 0.05 / 0.10 / 0.20. Binary framing at alpha = 0.10: ~87% of
evaluation patients in single-class sets, singleton accuracy ~0.98.

## Figure 1 — evaluation-pipeline architecture

```bash
python figures/render_fig1_architecture.py
```

Writes `figures/fig1_architecture.html` and
`figures/fig1_evaluation_architecture.png` (the PNG is git-ignored; commit
it manually if you want it versioned, or let the journal production team
regenerate from the script).

## Mapping to the manuscript

| Manuscript item | Source in this repository |
|---|---|
| Table 6 (paired deltas, Wilcoxon) | `decomposition_deltas.csv` |
| Figure 1 (two evaluation orders) | `figures/render_fig1_architecture.py` |
| Figure 10 (decomposition bars, reporting bias) | regenerated by Experiment A |
| Conformal tables (Sections 2.12) | `aps_summary.csv`, `aps_per_class_summary.csv` |
| Algorithm 1 | `latex/algorithm1_factor_decomposed_leakage.tex` |
| Figure 1 caption | `latex/figure1_caption.tex` |

## Troubleshooting

* `FileNotFoundError ... oof_*.csv.gz` — Experiment B needs the archived
  out-of-fold tables in `results/oof/`; see above.
* SMOTE fallback messages are expected for seeds where a minority class is
  smaller than k+1; the script degrades k gracefully and logs it.
* Wilcoxon "Sample size too small" warnings appear only in smoke tests
  (fewer than ~10 seeds); they are absent in the committed 50-seed outputs.
