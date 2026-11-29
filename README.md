# HCV Leakage Audit — leakage-free evaluation, factor-decomposed leakage ablation, and conformal prediction sets for HCV staging

This repository re-evaluates a published
machine-learning pipeline for hepatitis-C staging on the UCI HCV cohort
(615 patients, 9 serum analytes + Age/Sex), quantifies **exactly how much of
its headline performance is evaluation bias rather than signal**, attributes
the bias factor-by-factor, and adds **split-conformal prediction sets** as an
uncertainty-aware alternative to single-label reporting.

**The pipeline audited here** (impute all rows -> winsorise all rows -> SMOTE
all rows -> scale all rows -> split) was replicated from a published study on
the same dataset (Das et al., 2025, PLoS ONE; full citation in the manuscript).

## Headline result (50 paired seeds, median, four real classes)

| Model | Published order macro-F1 | Corrected order macro-F1 | Paired delta | Wilcoxon p |
|---|---|---|---|---|
| Logistic regression | 0.885 | 0.602 | +0.277 | 1.8e-15 |
| Decision tree | 0.959 | 0.524 | +0.440 | 1.8e-15 |
| Random forest | 0.994 | 0.608 | +0.388 | 1.8e-15 |
| SVM | 0.992 | 0.610 | +0.385 | 1.8e-15 |

Accuracy medians move from 90.75–99.25% (published order) to 87.6–92.5%
(corrected order). **Every point of the gap is evaluation bias, not model
skill**, and the four-factor ablation (Experiment A2) measures where it
enters — in both directions:

* **Add-one-in** (each factor leaked into the corrected order alone,
  test set still real patients): the imputer, winsor limits and scaler
  shift macro-F1 by a median of 0.000 (all two-sided Wilcoxon
  p >= 0.08), while **SMOTE before the split alone adds +0.08 (LR) to
  +0.35 (RF)**, p <= 4.0e-7 — through synthetic training rows alone.
* **Leave-one-out** (each factor returned to train-only fitting inside
  the published order): removing any single mild factor changes macro-F1
  by at most 0.004 (all n.s.); only removing SMOTE collapses the score
  (published 0.88–0.99 vs 0.55–0.63 with SMOTE train-only).
* **Two contamination channels**: SMOTE-before-split inflates the score
  both through training data (synthetic neighbours of test patients,
  +0.08 to +0.35) and through the test set itself (synthetic rows
  replacing real test patients, a further +0.24 to +0.41).

A second, independent audit result: even under the corrected protocol,
cherry-picking the best of 50 seeds inflates macro-F1 by **+0.19 to +0.33**
over the seed-median (`seed_selection_bias.csv`) — single-split reporting is
unreliable in both directions.

## What this repository contains

1. **Experiment A — leakage decomposition (by subtraction)**
   (`experiments/exp_leakage_decomposition.py`). Six pipeline arms
   (corrected; +imputer-on-all; +winsor-on-all; +scaler-on-all; all three
   mild leaks; published order), 50 stratified 70/15/15 splits (seeds 0–49),
   four models, paired-by-seed deltas with percentile intervals and Wilcoxon
   signed-rank tests. Committed outputs in `results/leakage_decomposition/`
   (summary, deltas, seed-selection bias, cross-check tables and the full
   1,200-row raw table; the bar figure regenerates deterministically in
   ~4 min).
2. **Experiment A2 (P1a) — four-factor ablation (direct isolation)**
   (`experiments/exp_p1a_factor_ablation.py`). Extends Experiment A in both
   directions: **add-one-in** onto the corrected order with SMOTE isolated
   for the first time (synthetic rows all placed in train; the real test
   patients untouched, so deltas are exactly paired), and **leave-one-out**
   from the published order (each mild step returned to train-only fitting
   inside the leaky pipeline, with a split-fixed pairing anchor). 11 arms x
   50 seeds x 4 models = 2,200 rows. Committed outputs:
   `p1a_factor_ablation_50_seeds_part1.csv`–`part4.csv` (the raw
   2,200-row table, committed as four seed-range files; concatenated
   with the header row kept once, they reconstitute the full
   `p1a_factor_ablation_50_seeds.csv` table), `p1a_summary.csv`,
   `p1a_addonein_and_leaveoneout_deltas.csv`,
   `p1a_factor_contribution_table.csv` (headline), `p1a_machinery_consistency.csv`,
   `p1a_determinism_anchor.csv`; the two-panel ablation figure regenerates
   deterministically (`p1a_ablation_figure.png`).
3. **Experiment B — split-conformal prediction sets (randomized APS)**
   (`experiments/exp_conformal_aps.py`). Romano et al. (2020) adaptive
   prediction sets over the archived out-of-fold probabilities, three outcome
   framings (four classes; three disease stages; healthy vs sick), alpha in
   {0.05, 0.10, 0.20}, 20 calibration/evaluation half-splits per
   (seed, model, arm). Committed outputs in `results/conformal/`. Empirical
   coverage tracks the guarantee (e.g. four classes, no class-weighting:
   0.951 / 0.901 / 0.799 at alpha = 0.05 / 0.10 / 0.20; mean set size
   1.25 / 1.11 / 0.93). In the binary framing at alpha = 0.10, 87% of
   patients receive a single-class (confident) set at 98% accuracy — a
   built-in referral rule.
4. **Manuscript assets**
   The companion manuscript (34 pp., 12 figures, 7 tables, Algorithm 1,
   ~40 references) was finalized in November 2026; the compiled DOCX/PDF
   are submission artifacts distributed separately — binaries are excluded
   from this repository by design (see `.gitignore`), and every figure in
   them regenerates from the committed scripts and data.
   * `latex/algorithm1_factor_decomposed_leakage.tex` — Algorithm 1 as a
     LaTeX `algorithm`/`algpseudocode`/`amsmath` float (both ablation
     directions).
   * `latex/figure1_caption.tex` — caption for the architecture figure.
   * `figures/render_fig1_architecture.py` — regenerates Figure 1
     (dual-path pipeline diagram with the four leak-injection points).
5. **Audit documentation**
   * `docs/01_code_review_findings.md` — blocking defects found in the
     original repository (execution-order bugs, notebook state, hygiene).
   * `docs/02_novelty_framework.md` — the five-pillar novelty argument and
     the evidence pointer for each pillar.
   * `docs/03_reproduction_guide.md` — environment, runtimes, prerequisites
     for Experiment B, and how outputs map to manuscript tables/figures.

## Repository layout

```
hcv-leakage-audit/
├── data/
│   └── hcvdat0.csv                    raw UCI HCV data, 615 rows (unchanged)
├── experiments/
│   ├── exp_leakage_decomposition.py   Experiment A (self-contained; ~4 min CPU)
│   ├── exp_p1a_factor_ablation.py     Experiment A2 (self-contained; ~12 min CPU)
│   └── exp_conformal_aps.py           Experiment B (needs archived OOF tables)
├── figures/
│   └── render_fig1_architecture.py    Figure 1 generator (Playwright)
├── latex/
│   ├── algorithm1_factor_decomposed_leakage.tex
│   └── figure1_caption.tex
├── results/
│   ├── leakage_decomposition/
│   │   ├── decomposition_summary.csv     median + 2.5/97.5 pct per arm x model
│   │   ├── decomposition_deltas.csv      paired deltas + Wilcoxon p
│   │   ├── seed_selection_bias.csv       best-of-50 vs seed-median
│   │   ├── crosscheck_vs_repo.csv        independent re-run vs audit baseline
│   │   ├── decomposition_50_seeds.csv    all 1,200 raw rows at full precision
│   │   ├── das_reanalysis_50_seeds.csv   audit reanalysis of the published pipeline
│   │   ├── p1a_factor_ablation_50_seeds_part1.csv  A2 raw, seeds 0-12 (572 rows)
│   │   ├── p1a_factor_ablation_50_seeds_part2.csv  A2 raw, seeds 13-24 (528 rows)
│   │   ├── p1a_factor_ablation_50_seeds_part3.csv  A2 raw, seeds 25-37 (572 rows)
│   │   ├── p1a_factor_ablation_50_seeds_part4.csv  A2 raw, seeds 38-49 (528 rows)
│   │   ├── p1a_summary.csv               A2 median + 2.5/97.5 pct per arm x model
│   │   ├── p1a_addonein_and_leaveoneout_deltas.csv  A2 paired deltas both families
│   │   ├── p1a_factor_contribution_table.csv  A2 headline: per-factor contributions
│   │   ├── p1a_machinery_consistency.csv A2 family-B vs family-A sanity check
│   │   ├── p1a_determinism_anchor.csv    A2 pub_all vs Experiment A crosscheck
│   │   └── p1a_ablation_figure.png       A2 two-panel ablation figure
│   ├── conformal/
│   │   ├── aps_summary.csv               coverage/size by outcome x model x arm x alpha
│   │   ├── aps_per_class_summary.csv     per-class coverage at alpha = 0.10
│   │   └── aps_per_seed.csv              per-seed aggregates
│   └── oof/                              fetch before Experiment B (docs/03)
└── docs/
    ├── 01_code_review_findings.md
    ├── 02_novelty_framework.md
    └── 03_reproduction_guide.md
```

## Quickstart

```bash
pip install -r requirements.txt

# Experiment A: leakage decomposition by subtraction (fully self-contained)
python experiments/exp_leakage_decomposition.py

# Experiment A2: four-factor ablation, direct isolation (self-contained;
# chunked mode for constrained environments: pass seed ranges, then finalize)
python experiments/exp_p1a_factor_ablation.py          # all 50 seeds + finalize
python experiments/exp_p1a_factor_ablation.py 0 9      # ...or chunk 1 of 5
python experiments/exp_p1a_factor_ablation.py finalize # merge chunks + stats

# Experiment B: conformal prediction sets (first fetch results/oof/*.csv.gz,
# see docs/03_reproduction_guide.md)
python experiments/exp_conformal_aps.py

# Figure 1 (optional): one-time `playwright install chromium`
python figures/render_fig1_architecture.py
```

Experiment A overwrites the committed CSVs in `results/leakage_decomposition/`
with freshly computed ones; re-running it should reproduce the committed
numbers exactly (same seeds, same library versions modulo minor version drift).

## Data provenance

`data/hcvdat0.csv` is the UCI Machine Learning Repository file
*HCV data (Liver Function Patients)* (Lichtinghagen, Klawonn & Hoffmann,
2013) — 615 rows, `Category` in {blood donor, suspect blood donor, hepatitis,
fibrosis, cirrhosis}, 31 missing lab values. It is redistributed here for
reproducibility under the dataset's Creative Commons BY 4.0 license; every
value is byte-for-byte unchanged and only the line endings were normalised
to LF (the upstream file uses CRLF).

The archived out-of-fold probability tables consumed by Experiment B
(`oof_*.csv.gz`) were produced by the original study's repeated 10-fold CV
notebooks and live in the companion repository
`omaralhajjaj4-star/hcv-ML-DS-project` under `results/`.

## Citation

If you use this audit or its numbers, please cite the manuscript
(completed November 2026, under submission) and the UCI dataset above.
A CITATION.cff will be added at submission time.

## License

MIT — see `LICENSE`. The dataset file keeps its own UCI license as noted
above.
