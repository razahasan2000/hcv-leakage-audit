# 02 — Five-pillar novelty framework (Q1 positioning)

The contribution of the manuscript is **evaluation methodology**, not a new
classifier: "new model + UCI dataset" papers on this exact cohort are already
abundant (e.g. Sharma et al. 2025, PMC11873153; Motamedi et al. 2025; Das et
al. 2025, PLoS ONE), and a further one would be desk-rejected. The five
pillars below, in descending order of strength, are what makes the work
novel. Each pillar names the file in this repository that carries its
evidence.

## Pillar 1 — First factor-decomposed leakage quantification (flagship)

Prior leakage studies (including our own audit) report the *total* effect of
a leaky order. To our knowledge, no published work on this cohort (or on
small, imbalanced clinical tabular data generally) decomposes the total into
per-factor contributions with paired statistics — measured in **both
directions** (Experiment A2, `exp_p1a_factor_ablation.py`):

* *Add-one-in* (each factor leaked alone into the corrected order; the
  real test patients are untouched, so deltas are exactly paired by seed):
  imputer-on-all-rows Δ median = 0.000 (p >= 0.30), winsor-limits Δ = 0.000
  (p >= 0.08), scaler Δ = 0.000 (p >= 0.61), all three mild leaks jointly
  Δ = 0.000 (p >= 0.41), whereas **SMOTE-before-split alone adds
  +0.078 (LR) / +0.245 (DT) / +0.350 (RF) / +0.335 (SVM) macro-F1 over the
  four real classes (p = 4.0e-7 to 8.9e-15)** — before a single synthetic
  row reaches the test set.
* *Leave-one-out* (each mild factor returned to train-only fitting inside
  the published order, paired via the split-fixed anchor arm): removing any
  one of them moves macro-F1 by at most 0.004 (all n.s.); the SMOTE-free
  residual of the published pipeline (all-mild arm) is likewise ≈ 0. Only
  removing SMOTE collapses the score (published-order medians 0.88–0.99 vs
  0.55–0.63).
* *Two contamination channels*: training-side (synthetic neighbours of test
  patients: +0.08 to +0.35, measured directly) plus test-side (synthetic
  rows replacing real test patients: +0.24 to +0.41, the published-minus-
  all-mild contrast).

Evidence: `results/leakage_decomposition/p1a_factor_contribution_table.csv`,
`p1a_addonein_and_leaveoneout_deltas.csv`, `p1a_ablation_figure.png`, and
the by-subtraction view in `decomposition_deltas.csv`; Algorithm 1 in
`latex/`.

**Claim hygiene.** "First / to our knowledge" statements must be backed by a
formal related-work search before submission (Web of Science / Scopus /
Semantic Scholar: *leakage decomposition*, *ablation data leakage*, *SMOTE
before split*, *preprocessing leakage quantification*). Until that search is
run, the manuscript should keep the hedged form.

## Pillar 2 — A named, reusable evaluation protocol

The corrected procedure (split first; fit every transform on training rows
only; 50 paired seeds; matched-seed deltas; percentile intervals + Wilcoxon)
is formalised as **Algorithm 1** so other authors can adopt it verbatim.
Naming and boxing the protocol (not just describing it) is a concrete,
citable artefact. Evidence: `latex/algorithm1_factor_decomposed_leakage.tex`.

## Pillar 3 — Reporting-bias quantification (seed selection)

Even under the corrected protocol, best-of-seeds reporting inflates macro-F1
by +0.19 to +0.33 and accuracy by up to +6.5 points. This reframes "accuracy
is structurally insufficient for imbalanced clinical data": accuracy medians
(88–92%) barely move between leaky and corrected orders while macro-F1
collapses, so any paper reporting only accuracy on this cohort is unauditable
from its own text. Evidence:
`results/leakage_decomposition/seed_selection_bias.csv`.

## Pillar 4 — Conformal prediction sets as the fix, not just the critique

Randomized APS over archived out-of-fold probabilities gives the first
coverage-guaranteeing uncertainty layer for this cohort, across three
outcome framings, with a clinical reading: at alpha = 0.10 in the binary
framing, 87% of patients get a confident single-class set at 98% accuracy,
and the rest are natural referral cases. Evidence:
`results/conformal/aps_summary.csv`, `aps_per_class_summary.csv`,
`aps_per_seed.csv`.

## Pillar 5 — Cross-cohort shift probe (exploratory, optional)

The COM725 Egyptian cohort (1,385 patients, stages 1–4 at near-uniform
24–26% shares) differs strongly from the UCI cohort (615 patients, 86.7%
healthy donors, 31 missing lab values), so it enables a downstream-shift
probe; the stage counts
and distributions are in the companion repository
(`egyptian_stage_counts.csv`, `egyptian_distributions.csv`). Keep this as a
short exploratory subsection, not a pillar claim, until a matched-pipeline
transfer experiment is run.

## Related-work anchors actually cited in the manuscript

* Das et al. 2025 (PLoS ONE) — the pipeline replicated and audited here.
* Romano et al. 2020 (NeurIPS) — randomized APS, basis of Experiment B.
* Kapoor & Narayanan 2023 (Patterns) — leakage taxonomy across fields; our
  factor decomposition instantiates their "preprocessing leakage" class for
  SMOTE-based clinical pipelines.
* Sharma et al. 2025 (PMC11873153); Motamedi et al. 2025; Hashem et al. 2017
  (TCBB) — prior ML on this cohort / HCV staging, establishing "new model +
  UCI data" saturation.
