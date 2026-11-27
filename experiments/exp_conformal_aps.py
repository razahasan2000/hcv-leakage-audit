"""Experiment B -- Conformal prediction sets (APS) on the repo's archived
out-of-fold probabilities, for three outcome framings.

Method: adaptive prediction sets (Romano et al. 2020, randomized APS) on
patient-level probabilities (mean over the 10 repeated-CV OOF folds).
Split-conformal: 20 stratified calibration/evaluation half-splits per
(seed, model, arm); calibration quantile qhat at level ceil((n+1)(1-alpha))/n.
Coverage and set sizes are evaluated only on the evaluation half.

Outputs: per-split CSV, per-seed aggregated CSV, cross-seed summary CSV,
per-class CSV (four classes @ alpha=0.10), and 3 figures.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

warnings.simplefilter("ignore", FutureWarning)

# Repo-relative paths. The split-conformal experiment consumes the ARCHIVED
# out-of-fold probability tables (oof_*.csv.gz) produced by the original
# study's repeated 10-fold CV; place them under results/oof/ (see README).
ROOT = Path(__file__).resolve().parents[1]
OOF_DIR = ROOT / "results" / "oof"
OUT = ROOT / "results" / "conformal"


def load_oof(fname):
    """Load an archived OOF table, accepting .csv.gz or decompressed .csv."""
    for cand in (OOF_DIR / fname, OOF_DIR / fname.replace(".csv.gz", ".csv")):
        if cand.exists():
            return pd.read_csv(cand)
    raise FileNotFoundError(
        f"{fname} not found in {OOF_DIR}. Download the oof_*.csv.gz archives "
        "from the companion repository (omaralhajjaj4-star/hcv-ML-DS-project, "
        "results/ folder) into results/oof/ before running this experiment.")

CONFIGS = {
    "four_classes": {
        "pattern": "oof_four_classes_seed{}.csv.gz",
        "prob_cols": ["p_Healthy", "p_Hepatitis", "p_Fibrosis", "p_Cirrhosis"],
    },
    "three_disease_stages": {
        "pattern": "oof_three_disease_stages_seed{}.csv.gz",
        "prob_cols": ["p_Hepatitis", "p_Fibrosis", "p_Cirrhosis"],
    },
    "healthy_vs_sick": {
        "pattern": "oof_healthy_vs_sick_seed{}.csv.gz",
        "prob_cols": ["p_Healthy", "p_Sick"],
    },
}
SEEDS = [42, 7, 123, 2024, 31415]
MODELS = ["Logistic regression", "Random forest", "Decision tree"]
ARMS = ["No correction", "Class weights"]
FIG_ARM = "No correction"
ALPHAS = [0.05, 0.10, 0.20]
N_SPLITS = 20


def aps_true_scores(P, y_idx, rng):
    """Randomized APS nonconformity score of the TRUE class."""
    n, K = P.shape
    order = np.argsort(-P, axis=1, kind="stable")
    P_sorted = np.take_along_axis(P, order, axis=1)
    cum = np.cumsum(P_sorted, axis=1)
    pos = (order == y_idx[:, None]).argmax(axis=1)
    prev = np.where(pos > 0, cum[np.arange(n), pos - 1], 0.0)
    u = rng.random(n)
    return prev + u * P_sorted[np.arange(n), pos]


def aps_qhat(scores, alpha):
    n = len(scores)
    idx = int(np.ceil((n + 1) * (1 - alpha))) - 1
    idx = min(max(idx, 0), n - 1)
    return np.sort(scores)[idx]


def aps_predict_sets(P, qhat, rng):
    """Prediction sets for every row: classes whose randomized APS score <= qhat."""
    n, K = P.shape
    order = np.argsort(-P, axis=1, kind="stable")
    P_sorted = np.take_along_axis(P, order, axis=1)
    cum = np.cumsum(P_sorted, axis=1)
    prev = np.hstack([np.zeros((n, 1)), cum[:, :-1]])
    u = rng.random((n, K))
    scores = prev + u * P_sorted
    include = scores <= qhat
    return [order[i][include[i]] for i in range(n)]


def patient_level(df, prob_cols):
    """Mean probability per patient across the 10 repeated-CV folds."""
    g = df.groupby("patient")
    P = g[prob_cols].mean()
    y = df.groupby("patient")["true"].first()
    P = P.loc[y.index]
    P = P / P.sum(axis=1).to_numpy()[:, None]  # renormalise defensively
    label_map = {c[2:]: i for i, c in enumerate(prob_cols)}  # 'Healthy' -> 0 ...
    y_idx = y.map(label_map).to_numpy()
    assert not np.isnan(y_idx).any(), f"unmapped labels: {y.unique()}"
    return P.to_numpy(), y_idx.astype(int)


def run_one(P, y_idx, alpha, rng_split, rng_aps):
    """One stratified calib/eval split -> metrics dict."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5,
                                 random_state=rng_split)
    cal_i, ev_i = next(sss.split(P, y_idx))
    sc = aps_true_scores(P[cal_i], y_idx[cal_i], np.random.default_rng(rng_aps))
    q = aps_qhat(sc, alpha)
    sets = aps_predict_sets(P[ev_i], q, np.random.default_rng(rng_aps + 1))
    y_ev = y_idx[ev_i]
    cov = np.mean([y_ev[i] in sets[i] for i in range(len(sets))])
    sizes = np.array([len(s) for s in sets])
    K = P.shape[1]
    single = sizes == 1
    singleton_acc = (np.mean([sets[i][0] == y_ev[i] for i in np.where(single)[0]])
                     if single.any() else np.nan)
    out = {
        "coverage": cov,
        "mean_size": sizes.mean(),
        "median_size": float(np.median(sizes)),
        "singleton_acc": singleton_acc,
        "top1_acc": np.mean(P[ev_i].argmax(axis=1) == y_ev),
        "n_eval": len(ev_i),
        "qhat": q,
        "sets": sets,
        "y_ev": y_ev,
    }
    for k in range(K + 1):
        out[f"frac_size{k}"] = float((sizes == k).mean())
    return out


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    rows = []
    perclass_rows = []
    for outcome, cfg in CONFIGS.items():
        K = len(cfg["prob_cols"])
        for seed in SEEDS:
            df = load_oof(cfg["pattern"].format(seed))
            df = df[df["model"].isin(MODELS) & df["arm"].isin(ARMS)]
            for model in MODELS:
                for arm in ARMS:
                    sub = df[(df["model"] == model) & (df["arm"] == arm)]
                    P, y_idx = patient_level(sub, cfg["prob_cols"])
                    for alpha in ALPHAS:
                        for split in range(N_SPLITS):
                            r = run_one(P, y_idx, alpha,
                                        rng_split=1000 * seed + split,
                                        rng_aps=777 * seed + 13 * split)
                            r.update({"outcome": outcome, "seed": seed,
                                      "model": model, "arm": arm,
                                      "alpha": alpha})
                            rows.append({k: v for k, v in r.items()
                                         if k not in ("sets", "y_ev")})
                            # per-class pooling at alpha=0.10
                            if alpha == 0.10:
                                for c in range(K):
                                    mask = r["y_ev"] == c
                                    n_c = int(mask.sum())
                                    if n_c == 0:
                                        continue
                                    cov_c = np.mean(
                                        [c in r["sets"][i]
                                         for i in np.where(mask)[0]])
                                    size_c = np.mean(
                                        [len(r["sets"][i])
                                         for i in np.where(mask)[0]])
                                    perclass_rows.append({
                                        "outcome": outcome, "seed": seed,
                                        "model": model, "arm": arm,
                                        "class": cfg["prob_cols"][c],
                                        "n_eval_class": n_c,
                                        "coverage_class": cov_c,
                                        "mean_size_class": size_c})
                    # binary extras per split already covered by frac_size_max
    per_split = pd.DataFrame(rows)
    per_split.to_csv(f"{OUT}/aps_per_split.csv", index=False)

    agg_cols = (["coverage", "mean_size", "singleton_acc", "top1_acc"]
                + [f"frac_size{k}" for k in range(5)]
                + ["median_size"])
    per_seed = (per_split
                .groupby(["outcome", "seed", "model", "arm", "alpha"])[agg_cols]
                .mean().reset_index())
    per_seed.to_csv(f"{OUT}/aps_per_seed.csv", index=False)

    summ = (per_seed.groupby(["outcome", "model", "arm", "alpha"])[agg_cols]
            .agg(["mean", "min", "max"]))
    summ.to_csv(f"{OUT}/aps_summary.csv")

    pc = pd.DataFrame(perclass_rows)
    pc.to_csv(f"{OUT}/aps_per_class_raw.csv", index=False)
    pc_summ = (pc.groupby(["outcome", "model", "arm", "class"])[
        ["n_eval_class", "coverage_class", "mean_size_class"]]
        .mean().reset_index())
    pc_summ.to_csv(f"{OUT}/aps_per_class_summary.csv", index=False)

    # ---------------- figures (arm = No correction, mean across models/seeds)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figarm = per_seed[per_seed["arm"] == FIG_ARM]
    outcomes = list(CONFIGS.keys())
    oc = {"four_classes": "#4C72B0", "three_disease_stages": "#DD8452",
          "healthy_vs_sick": "#55A868"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    ax = axes[0]
    ax.plot([0.05, 0.20], [0.05, 0.20], "k--", lw=1, label="perfect validity")
    for oc_name in outcomes:
        sub = figarm[figarm["outcome"] == oc_name].groupby("alpha")["coverage"]
        m = sub.mean()
        lo = figarm[figarm["outcome"] == oc_name].groupby("alpha")["coverage"].min()
        hi = figarm[figarm["outcome"] == oc_name].groupby("alpha")["coverage"].max()
        ax.plot(m.index, m.values, "o-", color=oc[oc_name], label=oc_name)
        ax.fill_between(m.index, lo, hi, color=oc[oc_name], alpha=0.15)
    ax.set_xlabel("Target miscoverage alpha")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("(a) Validity: coverage tracks the guarantee")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for oc_name in outcomes:
        sub = figarm[figarm["outcome"] == oc_name].groupby("alpha")["mean_size"]
        m = sub.mean()
        lo = figarm[figarm["outcome"] == oc_name].groupby("alpha")["mean_size"].min()
        hi = figarm[figarm["outcome"] == oc_name].groupby("alpha")["mean_size"].max()
        ax.plot(m.index, m.values, "o-", color=oc[oc_name], label=oc_name)
        ax.fill_between(m.index, lo, hi, color=oc[oc_name], alpha=0.15)
    ax.set_xlabel("Target miscoverage alpha")
    ax.set_ylabel("Mean prediction-set size")
    ax.set_title("(b) Efficiency: sets shrink as alpha grows")
    ax.grid(alpha=0.3)

    fig.savefig(f"{OUT}/fig_validity_efficiency.png", dpi=150)

    # per-class figure: four classes @ alpha 0.10, No correction
    pcs = pc_summ[(pc_summ["outcome"] == "four_classes")
                  & (pc_summ["arm"] == FIG_ARM)]
    class_agg = pcs.groupby("class")[["coverage_class", "mean_size_class"]].mean()
    class_lo = pcs.groupby("class")[["coverage_class", "mean_size_class"]].min()
    class_hi = pcs.groupby("class")[["coverage_class", "mean_size_class"]].max()
    order = ["p_Healthy", "p_Hepatitis", "p_Fibrosis", "p_Cirrhosis"]
    class_agg = class_agg.reindex(order)
    labels = [c[2:] for c in order]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    ax = axes[0]
    ax.bar(labels, class_agg["coverage_class"], color="#4C72B0",
           yerr=[class_agg["coverage_class"] - class_lo["coverage_class"],
                 class_hi["coverage_class"] - class_agg["coverage_class"]],
           capsize=4)
    ax.axhline(0.90, color="k", ls="--", lw=1)
    ax.text(3.45, 0.905, "90% target", fontsize=8, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Empirical coverage")
    ax.set_title("(a) Per-class coverage at alpha = 0.10")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(labels, class_agg["mean_size_class"], color="#DD8452",
           yerr=[class_agg["mean_size_class"] - class_lo["mean_size_class"],
                 class_hi["mean_size_class"] - class_agg["mean_size_class"]],
           capsize=4)
    ax.set_ylim(0, None)
    ax.set_ylabel("Mean prediction-set size")
    ax.set_title("(b) Per-class set size (patients of that true class)")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(f"{OUT}/fig_perclass_four_classes.png", dpi=150)

    # binary figure
    bin_cols = ["frac_size0", "frac_size1", "frac_size2", "singleton_acc"]
    bin_agg = (figarm[figarm["outcome"] == "healthy_vs_sick"]
               .groupby("alpha")[bin_cols].mean())
    bin_lo = (figarm[figarm["outcome"] == "healthy_vs_sick"]
              .groupby("alpha")[bin_cols].min())
    bin_hi = (figarm[figarm["outcome"] == "healthy_vs_sick"]
              .groupby("alpha")[bin_cols].max())
    fig, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
    series = [("frac_size1", "single-class set (confident)", "#4C72B0"),
              ("frac_size2", "two-class set = total uncertainty", "#C44E52"),
              ("frac_size0", "empty set = no decision supported", "#8172B3"),
              ("singleton_acc", "accuracy of confident calls", "#55A868")]
    for col, lab, colr in series:
        ax.plot(bin_agg.index, bin_agg[col], "o-", color=colr, label=lab)
        ax.fill_between(bin_agg.index, bin_lo[col], bin_hi[col],
                        color=colr, alpha=0.15)
    ax.set_xlabel("Target miscoverage alpha")
    ax.set_ylabel("Fraction of patients")
    ax.set_title("Healthy vs sick: behaviour of conformal referral\n"
                 "(mean over 3 models x 5 seeds, No correction)")
    ax.legend(fontsize=8, frameon=False)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    fig.savefig(f"{OUT}/fig_binary_abstention.png", dpi=150)

    print("== summary (arm = No correction), mean across models & seeds ==")
    show = summ.xs(FIG_ARM, level="arm")[[("coverage", "mean"),
                                          ("mean_size", "mean"),
                                          ("frac_size0", "mean")]]
    print(show.to_string())


if __name__ == "__main__":
    main()
