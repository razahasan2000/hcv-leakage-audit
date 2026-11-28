"""Experiment A2 (P1a) -- four-factor leakage ablation on the UCI HCV cohort.

Experiment A (exp_leakage_decomposition.py) established the total optimism of
the published order and showed that the three *mild* leaks (imputer, winsor
limits, scaler fitted on all rows) shift macro-F1 by ~0, so the whole
inflation was attributed to SMOTE-before-split *by subtraction*. This script
upgrades that inference to direct measurement, in both directions:

Family A -- add-one-in. Test set is the same real test patients as the
corrected arm in every variant, so deltas are exactly paired per seed:
  corrected      split first; imputer, winsor limits, SMOTE (k=4) and scaler
                 fit on train rows only
  add_impute     imputer fit on all 615 real rows before the split
  add_winsor     winsor limits computed from the train+test union
  add_scale      scaler fit on the preprocessed train+test union
  add_smote      SMOTE fit on the preprocessed train+test union; ALL synthetic
                 rows go to TRAIN; the test set keeps only real test patients.
                 Isolates the train-side contamination channel of
                 SMOTE-before-split (test rows are neighbours of synthetic
                 training rows).
  add_mild3      the three mild leaks together (identically: the published
                 order with SMOTE left train-only -- the leave-SMOTE-out arm
                 of the published pipeline)

Family B -- published-order family (test set is the balanced 15% of the SMOTE
pool, so synthetic rows appear in test as in the published study):
  pub_all        faithful published order, bit-identical procedure to
                 Experiment A's le_smote_full arm (determinism anchor)
  pub_fixed      same pipeline with the real-row split pre-assigned and the
                 synthetic rows split 70/15/15 per class (pairing anchor so
                 the leave-one-out arms below share the same real test rows)
  pub_no_impute  leave-one-out: imputer fit on the real-train rows only;
                 winsor, SMOTE and scaler stay on all rows
  pub_no_winsor  leave-one-out: winsor limits from the real-train rows only;
                 imputer, SMOTE and scaler stay on all rows
  pub_no_scale   leave-one-out: scaler fit on the pool-train part only;
                 imputer, winsor and SMOTE stay on all rows

Protocol identical to Experiment A: 70/15/15 stratified splits, models
LR / Decision tree / Random forest / SVC at default settings, 50 seeds
(0-49), mean imputation (as in the published pipeline), winsorising at the
5th/95th percentile, SMOTE with k_neighbors=4.

Outputs (results/leakage_decomposition/):
  p1a_factor_ablation_50_seeds.csv   raw rows (11 arms x 50 seeds x 4 models)
  p1a_summary.csv                    median + 95% interval per arm x model
  p1a_addonein_deltas.csv            family A paired deltas vs corrected
  p1a_leaveoneout_deltas.csv         family B paired deltas vs pub_fixed
  p1a_factor_contribution_table.csv  headline: per factor x model, both views
  p1a_ablation_figure.png            two-panel summary figure
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_leakage_decomposition as base
from exp_leakage_decomposition import (
    DAS_50SEEDS, LABEL4, LABEL5, NUM_COLS, OUT, SEEDS,
    impute, load_raw, make_models, scale_fit_on, smote_fit_resample,
    split_real, winsor_fit_limits,
)

warnings.simplefilter("ignore", FutureWarning)

FAMILY_A = ["corrected", "add_impute", "add_winsor", "add_scale",
            "add_smote", "add_mild3"]
FAMILY_B = ["pub_all", "pub_fixed", "pub_no_impute", "pub_no_winsor",
            "pub_no_scale"]
METRICS = ["Accuracy (%)", "Macro F1 (5 classes)",
           "Macro F1 (4 real classes)", "Balanced accuracy"]


# ---------------------------------------------------------------- family A
def run_family_a(variant, seed, X, y):
    """Add-one-in arms: split first, leak exactly the chosen factor(s)."""
    X_tr, X_te, y_tr, y_te = split_real(X, y, seed)
    leak_impute = variant in ("add_impute", "add_mild3")
    leak_winsor = variant in ("add_winsor", "add_mild3")
    leak_scale = variant in ("add_scale", "add_mild3")

    X_tr, X_te = impute(X if leak_impute else X_tr, X_tr, X_te)
    if leak_winsor:
        union = pd.concat([X_tr, X_te])
        X_tr, X_te = winsor_fit_limits(union, X_tr, X_te)
    else:
        X_tr, X_te = winsor_fit_limits(X_tr, X_tr, X_te)

    n_synth_train = 0
    n_synth_test = 0
    if variant == "add_smote":
        # SMOTE sees train+test; synthetic rows are appended after the
        # originals by imblearn and are ALL assigned to the training side,
        # so the test set stays the real test patients (controlled pairing).
        union = pd.concat([X_tr.reset_index(drop=True),
                           X_te.reset_index(drop=True)])
        union_y = pd.concat([y_tr.reset_index(drop=True),
                             y_te.reset_index(drop=True)])
        pool, pool_y = smote_fit_resample(union, union_y, seed)
        pool = pd.DataFrame(pool, columns=union.columns)
        pool_y = pd.Series(np.asarray(pool_y)).reset_index(drop=True)
        n_real = len(union)
        assert np.allclose(pool.values[:n_real], union.values, atol=1e-9)
        syn_X = pool.iloc[n_real:].reset_index(drop=True)
        syn_y = pool_y.iloc[n_real:].reset_index(drop=True)
        n_synth_train = len(syn_X)
        X_tr = pd.concat([X_tr.reset_index(drop=True), syn_X])
        y_tr = pd.concat([y_tr.reset_index(drop=True), syn_y])

    scale_src = (pd.concat([X_tr, X_te]) if leak_scale else X_tr)
    X_tr_arr, X_te_arr = scale_fit_on(scale_src, X_tr, X_te)
    return evaluate(X_tr_arr, y_tr, X_te_arr, y_te, variant, seed,
                    n_synth_train, n_synth_test)


# ---------------------------------------------------------------- family B
def real_split_indices(y, seed):
    """70/15/15 stratified assignment of the real rows (validation unused)."""
    idx = np.arange(len(y))
    idx_tr, idx_rest, _, y_rest = train_test_split(
        idx, np.asarray(y), test_size=0.3, random_state=seed, stratify=y)
    idx_te, _, _, _ = train_test_split(
        idx_rest, y_rest, test_size=0.5, random_state=seed,
        stratify=y_rest)
    return idx_tr, idx_te


def run_family_b(variant, seed, X, y):
    """Published-order arms; SMOTE (and per arm all but one step) on all rows."""
    idx_tr, idx_te = real_split_indices(y, seed)

    # step 1 -- mean imputation over all real rows (fit source per variant)
    if variant == "pub_no_impute":
        imp = SimpleImputer(strategy="mean").fit(X.iloc[idx_tr])
        X_imp = pd.DataFrame(imp.transform(X), columns=X.columns)
    else:
        X_imp = pd.DataFrame(SimpleImputer(strategy="mean").fit_transform(X),
                             columns=X.columns)

    # step 2 -- winsorising at the 5th/95th percentile (limits per variant)
    if variant == "pub_no_winsor":
        low = X_imp.iloc[idx_tr][NUM_COLS].quantile(0.05)
        high = X_imp.iloc[idx_tr][NUM_COLS].quantile(0.95)
    else:
        low = X_imp[NUM_COLS].quantile(0.05)
        high = X_imp[NUM_COLS].quantile(0.95)
    X_imp[NUM_COLS] = X_imp[NUM_COLS].clip(lower=low, upper=high, axis=1)

    # step 3 -- SMOTE over all real rows (leaks in every family-B arm)
    pool, pool_y = smote_fit_resample(X_imp, y, seed)
    pool = pd.DataFrame(pool, columns=X.columns)
    pool_y = pd.Series(np.asarray(pool_y)).reset_index(drop=True)
    n_real = len(X_imp)
    assert np.allclose(pool.values[:n_real], X_imp.values, atol=1e-9)
    syn_mask = np.arange(len(pool)) >= n_real

    # step 4 -- split assignment
    n_synth_test = 0
    if variant == "pub_all":
        # faithful: stratified 70/15/15 split of the whole pool
        X_tr, X_rest, y_tr, y_rest = train_test_split(
            pool, pool_y, test_size=0.3, random_state=seed, stratify=pool_y)
        X_te, _, y_te, _ = train_test_split(
            X_rest, y_rest, test_size=0.5, random_state=seed,
            stratify=y_rest)
        n_synth_test = int((np.asarray(y_te.index) >= n_real).sum())
    else:
        # fixed: real rows keep their assignment; synthetics split per class
        syn_idx = np.flatnonzero(syn_mask)
        syn_lab = pool_y.values[syn_idx]
        s_tr, s_rest, _, s_rest_lab = train_test_split(
            syn_idx, syn_lab, test_size=0.3, random_state=seed,
            stratify=syn_lab)
        s_te, _, _, _ = train_test_split(
            s_rest, s_rest_lab, test_size=0.5, random_state=seed,
            stratify=s_rest_lab)
        tr_idx = np.concatenate([idx_tr, s_tr])
        te_idx = np.concatenate([idx_te, s_te])
        X_tr, y_tr = pool.iloc[tr_idx], pool_y.values[tr_idx]
        X_te, y_te = pool.iloc[te_idx], pool_y.values[te_idx]
        n_synth_test = int(len(s_te))

    # step 5 -- scaling (fit source per variant)
    if variant == "pub_no_scale":
        sc = StandardScaler().fit(X_tr)
        X_tr_arr, X_te_arr = sc.transform(X_tr), sc.transform(X_te)
    else:
        X_tr_arr, X_te_arr = scale_fit_on(pool, X_tr, X_te)
    return evaluate(X_tr_arr, y_tr, X_te_arr, y_te, variant, seed,
                    len(X_tr) - len(idx_tr), n_synth_test)


# ---------------------------------------------------------------- shared
def evaluate(X_tr, y_tr, X_te, y_te, variant, seed, n_synth_train,
             n_synth_test):
    rows = []
    for name, model in make_models(seed).items():
        preds = model.fit(X_tr, y_tr).predict(X_te)
        rows.append({
            "Seed": seed, "Family": ("A" if variant in FAMILY_A else "B"),
            "Variant": variant, "Model": name,
            "Accuracy (%)": accuracy_score(y_te, preds) * 100,
            "Macro F1 (5 classes)": f1_score(y_te, preds, labels=LABEL5,
                                             average="macro", zero_division=0),
            "Macro F1 (4 real classes)": f1_score(y_te, preds, labels=LABEL4,
                                                  average="macro",
                                                  zero_division=0),
            "Balanced accuracy": balanced_accuracy_score(y_te, preds),
            "Train n": len(y_tr), "Test n": len(y_te),
            "Synthetic in train": n_synth_train,
            "Synthetic in test": n_synth_test,
        })
    return rows


def paired_deltas(res, arm, ref, family_label):
    """Paired-by-(seed, model) deltas of arm vs reference arm + Wilcoxon."""
    out = []
    a = res[res["Variant"] == arm].set_index(["Seed", "Model"])
    b = res[res["Variant"] == ref].set_index(["Seed", "Model"])
    models = res["Model"].unique()
    for model in models:
        for metric in METRICS:
            d = (a.loc[(slice(None), model), metric].droplevel("Model")
                 - b.loc[(slice(None), model), metric].droplevel("Model"))
            try:
                _, p = stats.wilcoxon(d, zero_method="zsplit")
            except ValueError:
                p = 1.0
            out.append({
                "Family": family_label, "Arm": arm, "Reference": ref,
                "Model": model, "Metric": metric,
                "Delta median": d.median(),
                "Delta q025": d.quantile(0.025),
                "Delta q975": d.quantile(0.975),
                "Wilcoxon p (two-sided)": p})
    return out


def run_seeds(seed_start, seed_end):
    """Run a chunk of seeds and persist the raw rows (sandbox-safe chunking)."""
    X, y = load_raw()
    all_rows = []
    for seed in range(seed_start, seed_end + 1):
        for variant in FAMILY_A + FAMILY_B:
            if variant in FAMILY_A:
                all_rows.extend(run_family_a(variant, seed, X, y))
            else:
                all_rows.extend(run_family_b(variant, seed, X, y))
        print(f"seed {seed} done", flush=True)
    part = pd.DataFrame(all_rows)
    name = OUT / f"p1a_raw_part_{seed_start}_{seed_end}.csv"
    part.to_csv(name, index=False)
    print(f"wrote {name} ({len(part)} rows)")
    if base.k_fallback_log:
        print("SMOTE k fallback used in", len(base.k_fallback_log),
              "arm-run(s):", base.k_fallback_log[:5])


def finalize():
    """Merge all seed chunks and produce summaries, deltas and the figure."""
    parts = sorted(OUT.glob("p1a_raw_part_*.csv"))
    res = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    assert res["Seed"].nunique() == 50, f"missing seeds: {sorted(res['Seed'].unique())}"
    assert len(res) == 50 * 11 * 4, f"unexpected row count {len(res)}"
    res = res.sort_values(["Seed", "Variant", "Model"])
    res.to_csv(OUT / "p1a_factor_ablation_50_seeds.csv", index=False)
    print("raw rows:", len(res))

    # ---- summary: median and 95% interval per arm x model
    g = res.groupby(["Family", "Variant", "Model"], sort=False)[METRICS]
    models = sorted(res["Model"].unique())
    order = pd.MultiIndex.from_tuples(
        [("A", v, m) for v in FAMILY_A for m in models]
        + [("B", v, m) for v in FAMILY_B for m in models],
        names=["Family", "Variant", "Model"])
    summary = (g.median()
               .rename(columns=lambda c: c + " median")
               .join(g.quantile(0.025).rename(columns=lambda c: c + " q025"))
               .join(g.quantile(0.975).rename(columns=lambda c: c + " q975"))
               .reindex(order))
    summary.to_csv(OUT / "p1a_summary.csv")

    # ---- paired deltas, both families
    delta_rows = []
    for arm in FAMILY_A[1:]:
        delta_rows.extend(paired_deltas(res, arm, "corrected",
                                        "A add-one-in"))
    for arm in ["pub_no_impute", "pub_no_winsor", "pub_no_scale"]:
        delta_rows.extend(paired_deltas(res, arm, "pub_fixed",
                                        "B leave-one-out"))
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(OUT / "p1a_addonein_and_leaveoneout_deltas.csv",
                  index=False)

    # ---- headline factor-contribution table (primary metric: macro F1, 4 real)
    # Both delta columns are oriented "contribution of the factor"
    # (leaky pipeline minus its clean counterpart; positive = the leak
    # inflates the metric).
    metric0 = "Macro F1 (4 real classes)"
    contrib = deltas[deltas["Metric"] == metric0].copy()
    cell = {(r["Family"], r["Arm"], r["Model"]): r for r in delta_rows
            if r["Metric"] == metric0}

    def row(model, factor, add_arm, loo_arm, loo_family="B leave-one-out",
            flip_loo=True):
        a = cell[("A add-one-in", add_arm, model)]
        out = {"Model": model, "Factor": factor,
               "Add-one-in delta median": a["Delta median"],
               "Add-one-in q025": a["Delta q025"],
               "Add-one-in q975": a["Delta q975"],
               "Add-one-in p": a["Wilcoxon p (two-sided)"]}
        if loo_arm in FAMILY_B:  # paired within family B
            l = cell[(loo_family, loo_arm, model)]
            sgn = -1.0 if flip_loo else 1.0
            out.update({"Leave-one-out delta median": sgn * l["Delta median"],
                        "Leave-one-out q025": sgn * l["Delta q975"],
                        "Leave-one-out q975": sgn * l["Delta q025"],
                        "Leave-one-out p": l["Wilcoxon p (two-sided)"],
                        "Note": "paired by seed"})
        else:
            # SMOTE defines family B's balanced test set, so a paired
            # leave-one-out is impossible; report the descriptive contrast
            # pub_all vs add_mild3 (published order with SMOTE train-only),
            # per seed, same seed but different test sets by design.
            d = (res[(res["Variant"] == "pub_all")
                     & (res["Model"] == model)][metric0].to_numpy()
                 - res[(res["Variant"] == "add_mild3")
                       & (res["Model"] == model)][metric0].to_numpy())
            out.update({"Leave-one-out delta median": float(np.median(d)),
                        "Leave-one-out q025": float(np.quantile(d, 0.025)),
                        "Leave-one-out q975": float(np.quantile(d, 0.975)),
                        "Leave-one-out p": np.nan,
                        "Note": "unpaired (test sets differ by design)"})
        return out

    head = []
    for model in sorted(res["Model"].unique()):
        head.append(row(model, "imputer fit on all rows",
                        "add_impute", "pub_no_impute"))
        head.append(row(model, "winsor limits from all rows",
                        "add_winsor", "pub_no_winsor"))
        head.append(row(model, "scaler fit on all rows",
                        "add_scale", "pub_no_scale"))
        head.append(row(model, "SMOTE before split",
                        "add_smote", "add_mild3"))
    pd.DataFrame(head).to_csv(OUT / "p1a_factor_contribution_table.csv",
                              index=False)

    # ---- machinery consistency: total-optimism check family B vs family A
    cons_rows = []
    for model in sorted(res["Model"].unique()):
        for metric in METRICS:
            b = res[(res["Variant"] == "pub_fixed")
                    & (res["Model"] == model)][metric].median()
            a = res[(res["Variant"] == "add_mild3")
                    & (res["Model"] == model)][metric].median()
            cons_rows.append({"Model": model, "Metric": metric,
                              "pub_fixed median": b, "add_mild3 median": a,
                              "Diff (B minus A)": b - a})
    pd.DataFrame(cons_rows).to_csv(OUT / "p1a_machinery_consistency.csv",
                                   index=False)

    # ---- determinism anchor: pub_all must reproduce Experiment A's
    #      le_smote_full arm within environment-level numeric drift
    #      (identical procedure per seed; DT is chaotic to BLAS reduction
    #      order, so medians are compared with metric-aware tolerances)
    if (OUT / "decomposition_50_seeds.csv").exists():
        prev = pd.read_csv(OUT / "decomposition_50_seeds.csv")
        prev = prev[prev["Variant"] == "le_smote_full"]
        anchor_rows = []
        for model in sorted(res["Model"].unique()):
            for metric in METRICS:
                m_new = res[(res["Variant"] == "pub_all")
                            & (res["Model"] == model)][metric].median()
                m_old = prev[prev["Model"] == model][metric].median()
                anchor_rows.append({"Model": model, "Metric": metric,
                                    "pub_all median": m_new,
                                    "le_smote_full median": m_old,
                                    "Abs diff": abs(m_new - m_old)})
        anchor = pd.DataFrame(anchor_rows)
        anchor.to_csv(OUT / "p1a_determinism_anchor.csv", index=False)
        ok = anchor.apply(
            lambda r: r["Abs diff"] <= (1.0 if r["Metric"] == "Accuracy (%)"
                                        else 0.01), axis=1).all()
        print("determinism anchor pub_all vs le_smote_full:")
        print(anchor.to_string(index=False))
        print("anchor within tolerance:", bool(ok))

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nice_a = {"corrected": "Corrected\n(baseline)",
              "add_impute": "+ imputer\n(all rows)",
              "add_winsor": "+ winsor\n(all rows)",
              "add_scale": "+ scaler\n(all rows)",
              "add_smote": "+ SMOTE\n(all rows)",
              "add_mild3": "+ all three\nmild leaks"}
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    models = sorted(res["Model"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4),
                             constrained_layout=True)
    metric = metric0

    ax = axes[0]
    width = 0.2
    xs = np.arange(len(FAMILY_A))
    for j, model in enumerate(models):
        med = [res[(res["Variant"] == v) & (res["Model"] == model)][metric]
               .median() for v in FAMILY_A]
        ax.bar(xs + (j - 1.5) * width, med, width, label=model,
               color=colors[j])
        pub_med = res[(res["Variant"] == "pub_all")
                      & (res["Model"] == model)][metric].median()
        ax.axhline(pub_med, color=colors[j], ls="--", lw=1, alpha=0.55)
    ax.set_xticks(xs)
    ax.set_xticklabels([nice_a[v] for v in FAMILY_A], fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Median macro F1, 4 real classes (50 seeds)")
    ax.set_title("(a) Add-one-in: leak one factor at a time\n"
                 "(test set = real patients in every arm)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    loo_arms = ["pub_all", "pub_fixed", "pub_no_impute", "pub_no_winsor",
                "pub_no_scale"]
    nice_b = ["Published\n(all 4 factors)", "Published\n(fixed split)",
              "leave imputer\ntrain-only", "leave winsor\ntrain-only",
              "leave scaler\ntrain-only"]
    width = 0.2
    xs2 = np.arange(len(loo_arms))
    for j, model in enumerate(models):
        med = [res[(res["Variant"] == v) & (res["Model"] == model)][metric]
               .median() for v in loo_arms]
        ax.bar(xs2 + (j - 1.5) * width, med, width, label=model,
               color=colors[j])
    ax.set_xticks(xs2)
    ax.set_xticklabels(nice_b, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Median macro F1, 4 real classes (50 seeds)")
    ax.set_title("(b) Leave-one-out: published order minus one factor\n"
                 "(balanced test set with synthetic rows)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)

    fig.savefig(OUT / "p1a_ablation_figure.png", dpi=150)
    print("figure saved")

    show = summary[[c for c in summary.columns if "median" in c]]
    print(show.round(4).to_string())


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "finalize":
        finalize()
    elif len(args) == 2:
        run_seeds(int(args[0]), int(args[1]))
    else:
        run_seeds(0, 49)
        finalize()
