"""Experiment A -- Leakage factor decomposition on the UCI HCV cohort (615 patients).

Question: how much optimistic bias does EACH leakage mechanism contribute,
individually and combined, in the pipeline replicated from Das et al. 2025?

Variants (all else held at the corrected protocol, one factor leaked at a time):
  corrected      split first; imputer, winsor limits, SMOTE, scaler fit on train only
  le_impute      imputer fitted on ALL real rows before the split
  le_winsor      winsorisation limits computed from train+test union
  le_scale       scaler fitted on train+test union (SMOTE stays train-only)
  le_mild_all    the three mild leaks combined
  le_smote_full  published order: impute all -> winsor all -> SMOTE all -> scale all -> split

Protocol mirrors repo data_leakage.ipynb: 70/15/15 stratified split (validation unused),
models LR / Decision tree / Random forest / SVC at default settings, 50 seeds (0-49).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", FutureWarning)

# Repo-relative paths (this repository is self-contained: data/hcvdat0.csv is the
# raw UCI HCV file). DAS_50SEEDS is the audit's own 50-seed reanalysis of the
# published pipeline, shipped under results/leakage_decomposition/.
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "hcvdat0.csv"
OUT = ROOT / "results" / "leakage_decomposition"
DAS_50SEEDS = OUT / "das_reanalysis_50_seeds.csv"
NUM_COLS = ["Age", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CREA", "GGT", "PROT"]
CLASSES = ["Blood Donor", "Suspect Blood Donor", "Hepatitis", "Fibrosis", "Cirrhosis"]
LABEL5 = [0, 1, 2, 3, 4]
LABEL4 = [0, 2, 3, 4]
SEEDS = range(50)
VARIANTS = ["corrected", "le_impute", "le_winsor", "le_scale", "le_mild_all", "le_smote_full"]
K_SMOTE = 4
k_fallback_log = []


def load_raw():
    df = pd.read_csv(RAW)
    df = df.drop(columns=["Unnamed: 0"])
    df["Category"] = df["Category"].str.replace(r"^[^=]*=", "", regex=True)
    df["Category"] = df["Category"].map(
        {"Blood Donor": 0, "suspect Blood Donor": 1, "Hepatitis": 2,
         "Fibrosis": 3, "Cirrhosis": 4})
    df["Sex"] = LabelEncoder().fit_transform(df["Sex"])
    assert len(df) == 615 and df["Category"].notna().all()
    X = df.drop(columns=["Category"])
    y = df["Category"]
    return X, y


def smote_fit_resample(X, y, seed):
    """SMOTE with k_neighbors=4, falling back if a minority class is too small."""
    counts = y.value_counts()
    n_min = int(counts.min())
    k = min(K_SMOTE, n_min - 1)
    if k < 1:
        return X, y
    if k < K_SMOTE:
        k_fallback_log.append((seed, n_min, k))
    from imblearn.over_sampling import SMOTE
    return SMOTE(k_neighbors=k, random_state=seed).fit_resample(X, y)


def make_models(seed):
    return {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision tree": DecisionTreeClassifier(random_state=seed),
        "Random forest": RandomForestClassifier(random_state=seed),
        "SVM": SVC(random_state=seed),
    }


def split_real(X, y, seed):
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y)
    _, X_te, _, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=seed, stratify=y_rest)
    return X_tr, X_te, y_tr, y_te


def impute(train_fit_on, X_tr, X_te):
    """Fit on train_fit_on, transform both; returns DataFrames with columns kept."""
    imp = SimpleImputer(strategy="mean").fit(train_fit_on)
    cols = X_tr.columns
    return (pd.DataFrame(imp.transform(X_tr), columns=cols),
            pd.DataFrame(imp.transform(X_te), columns=cols))


def winsor_fit_limits(src, X_tr, X_te):
    low = src[NUM_COLS].quantile(0.05)
    high = src[NUM_COLS].quantile(0.95)
    for frame in (X_tr, X_te):
        frame[NUM_COLS] = frame[NUM_COLS].clip(lower=low, upper=high, axis=1)
    return X_tr, X_te


def scale_fit_on(src, X_tr, X_te):
    sc = StandardScaler().fit(src)
    return sc.transform(X_tr), sc.transform(X_te)


def run_variant(variant, seed, X, y):
    X_tr, X_te, y_tr, y_te = split_real(X, y, seed)

    if variant == "corrected":
        X_tr, X_te = impute(X_tr, X_tr, X_te)
        X_tr, X_te = winsor_fit_limits(X_tr, X_tr, X_te)
        X_tr, y_tr = smote_fit_resample(X_tr, y_tr, seed)
        X_tr, X_te = scale_fit_on(X_tr, X_tr, X_te)

    elif variant == "le_impute":
        # leak ONLY the imputer: mean of all real rows
        X_tr, X_te = impute(X, X_tr, X_te)
        X_tr, X_te = winsor_fit_limits(X_tr, X_tr, X_te)
        X_tr, y_tr = smote_fit_resample(X_tr, y_tr, seed)
        X_tr, X_te = scale_fit_on(X_tr, X_tr, X_te)

    elif variant == "le_winsor":
        X_tr, X_te = impute(X_tr, X_tr, X_te)
        # leak ONLY the winsor limits: computed on train+test union
        union = pd.concat([X_tr, X_te])
        X_tr, X_te = winsor_fit_limits(union, X_tr, X_te)
        X_tr, y_tr = smote_fit_resample(X_tr, y_tr, seed)
        X_tr, X_te = scale_fit_on(X_tr, X_tr, X_te)

    elif variant == "le_scale":
        X_tr, X_te = impute(X_tr, X_tr, X_te)
        X_tr, X_te = winsor_fit_limits(X_tr, X_tr, X_te)
        X_tr, y_tr = smote_fit_resample(X_tr, y_tr, seed)
        # leak ONLY the scaler: fitted on the preprocessed real train+test union
        union = pd.concat([X_tr, X_te])
        X_tr, X_te = scale_fit_on(union, X_tr, X_te)

    elif variant == "le_mild_all":
        X_tr, X_te = impute(X, X_tr, X_te)
        union = pd.concat([X_tr, X_te])
        X_tr, X_te = winsor_fit_limits(union, X_tr, X_te)
        X_tr, y_tr = smote_fit_resample(X_tr, y_tr, seed)
        union = pd.concat([pd.DataFrame(X_tr), pd.DataFrame(X_te)])
        X_tr, X_te = scale_fit_on(union, X_tr, X_te)

    elif variant == "le_smote_full":
        # published order: impute all -> winsor all -> SMOTE all -> scale all -> split
        X_all = pd.DataFrame(SimpleImputer(strategy="mean").fit_transform(X),
                             columns=X.columns)
        low = X_all[NUM_COLS].quantile(0.05)
        high = X_all[NUM_COLS].quantile(0.95)
        X_all[NUM_COLS] = X_all[NUM_COLS].clip(lower=low, upper=high, axis=1)
        X_all, y_all = smote_fit_resample(X_all, y, seed)
        X_all = StandardScaler().fit_transform(X_all)
        X_tr, X_rest, y_tr, y_rest = train_test_split(
            X_all, y_all, test_size=0.3, random_state=seed, stratify=y_all)
        _, X_te, _, y_te = train_test_split(
            X_rest, y_rest, test_size=0.5, random_state=seed, stratify=y_rest)

    rows = []
    for name, model in make_models(seed).items():
        preds = model.fit(X_tr, y_tr).predict(X_te)
        rows.append({
            "Seed": seed, "Variant": variant, "Model": name,
            "Accuracy (%)": accuracy_score(y_te, preds) * 100,
            "Macro F1 (5 classes)": f1_score(y_te, preds, labels=LABEL5,
                                             average="macro", zero_division=0),
            "Macro F1 (4 real classes)": f1_score(y_te, preds, labels=LABEL4,
                                                  average="macro", zero_division=0),
            "Balanced accuracy": balanced_accuracy_score(y_te, preds),
            "Test n": len(y_te),
            "Test suspect donors": int((np.asarray(y_te) == 1).sum()),
        })
    return rows


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    X, y = load_raw()
    all_rows = []
    for seed in SEEDS:
        for variant in VARIANTS:
            all_rows.extend(run_variant(variant, seed, X, y))
        if (seed + 1) % 10 == 0:
            print(f"seed {seed + 1}/50 done", flush=True)
    res = pd.DataFrame(all_rows)
    res.to_csv(f"{OUT}/decomposition_50_seeds.csv", index=False)
    print("raw rows:", len(res))
    if k_fallback_log:
        print("SMOTE k fallback used in", len(k_fallback_log), "seed(s):",
              k_fallback_log[:5])

    # ---- summary: median and 95% interval per variant x model
    metrics = ["Accuracy (%)", "Macro F1 (5 classes)",
               "Macro F1 (4 real classes)", "Balanced accuracy"]
    g = res.groupby(["Variant", "Model"], sort=False)[metrics]
    order = {v: i for i, v in enumerate(VARIANTS)}
    summary = (g.median()
               .rename(columns=lambda c: c + " median")
               .join(g.quantile(0.025).rename(columns=lambda c: c + " q025"))
               .join(g.quantile(0.975).rename(columns=lambda c: c + " q975")))
    summary = summary.reindex(
        pd.MultiIndex.from_product(
            [VARIANTS, sorted(res["Model"].unique())],
            names=["Variant", "Model"]))
    summary.to_csv(f"{OUT}/decomposition_summary.csv")

    # ---- paired deltas vs corrected baseline (by seed), Wilcoxon signed-rank
    delta_rows = []
    base = res[res["Variant"] == "corrected"].set_index(["Seed", "Model"])
    for variant in VARIANTS[1:]:
        cur = res[res["Variant"] == variant].set_index(["Seed", "Model"])
        for model in res["Model"].unique():
            for metric in metrics:
                d = (cur.loc[(slice(None), model), metric].droplevel("Model")
                     - base.loc[(slice(None), model), metric].droplevel("Model"))
                try:
                    stat, p = stats.wilcoxon(d, zero_method="zsplit")
                except ValueError:
                    stat, p = np.nan, 1.0
                delta_rows.append({
                    "Variant": variant, "Model": model, "Metric": metric,
                    "Delta median": d.median(),
                    "Delta q025": d.quantile(0.025),
                    "Delta q975": d.quantile(0.975),
                    "Wilcoxon p (two-sided)": p})
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(f"{OUT}/decomposition_deltas.csv", index=False)

    # ---- seed-selection (reporting) bias: best-of-50 vs median on the corrected pipeline
    sel = res[res["Variant"] == "corrected"]
    sel_rows = []
    for model in sel["Model"].unique():
        for metric in metrics:
            vals = sel[sel["Model"] == model][metric]
            sel_rows.append({"Model": model, "Metric": metric,
                             "Median of 50 seeds": vals.median(),
                             "Best single seed": vals.max(),
                             "Optimism (best - median)": vals.max() - vals.median()})
    pd.DataFrame(sel_rows).to_csv(f"{OUT}/seed_selection_bias.csv", index=False)

    # ---- cross-validate against the audit's own 50-seed reanalysis
    if DAS_50SEEDS.exists():
        repo = pd.read_csv(DAS_50SEEDS)
        pairs = {"Published": "le_smote_full", "Corrected": "corrected"}
        cmp_rows = []
        for repo_v, my_v in pairs.items():
            for model in repo["Model"].unique():
                for metric in ["Accuracy (%)", "Macro F1 (5 classes)",
                               "Macro F1 (4 real classes)"]:
                    r = repo[(repo["Version"] == repo_v)
                             & (repo["Model"] == model)][metric].median()
                    m = res[(res["Variant"] == my_v)
                            & (res["Model"] == model)][metric].median()
                    cmp_rows.append({"Version": repo_v, "Model": model,
                                     "Metric": metric, "Repo median": r,
                                     "Re-run median": m, "Abs diff": abs(r - m)})
        cmp_df = pd.DataFrame(cmp_rows)
        cmp_df.to_csv(f"{OUT}/crosscheck_vs_repo.csv", index=False)
        print("max abs diff vs repo:", cmp_df["Abs diff"].max())
    else:
        print("crosscheck skipped: das_reanalysis_50_seeds.csv not found")

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nice = {"corrected": "Corrected\n(baseline)",
            "le_impute": "+ imputer\nfit on all rows",
            "le_winsor": "+ winsor limits\nfrom all rows",
            "le_scale": "+ scaler fit\non all rows",
            "le_mild_all": "+ all three\nmild leaks",
            "le_smote_full": "SMOTE before split\n(published order)"}
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
    models = sorted(res["Model"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    ax = axes[0]
    metric = "Macro F1 (4 real classes)"
    width = 0.13
    xs = np.arange(len(VARIANTS))
    for j, model in enumerate(models):
        med = [res[(res["Variant"] == v) & (res["Model"] == model)][metric].median()
               for v in VARIANTS]
        ax.bar(xs + (j - 1.5) * width, med, width, label=model, color=colors[j])
    ax.set_xticks(xs)
    ax.set_xticklabels([nice[v] for v in VARIANTS], fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Median macro F1, 4 real classes (50 seeds)")
    ax.set_title("(a) Leakage decomposition: one factor at a time")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    metric2 = "Macro F1 (5 classes)"
    xs2 = np.arange(len(models))
    for j, model in enumerate(models):
        vals = sel[sel["Model"] == model][metric2]
        med, best = vals.median(), vals.max()
        ax.bar(j - 0.18, med, 0.34, color="#4C72B0",
               label="Median of 50 seeds" if j == 0 else None)
        ax.bar(j + 0.18, best, 0.34, color="#C44E52",
               label="Best single seed" if j == 0 else None)
        ax.annotate(f"+{best - med:.2f}", xy=(j, best), xytext=(j, min(best + 0.04, 1.04)),
                    ha="center", fontsize=8.5)
    ax.set_xticks(xs2)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro F1, 5 classes (corrected pipeline)")
    ax.set_title("(b) Reporting bias: cherry-picking the best seed")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    fig.savefig(f"{OUT}/decomposition_figure.png", dpi=150)
    print("figure saved")
    print(summary[[c for c in summary.columns if "median" in c]].to_string())


if __name__ == "__main__":
    main()
