import numpy as np
import pandas as pd
# Analysis module for section 5 of the report

# each model's results file and the name of its log likelihood column
MODELS = {
    "baseline": "test_gauss_ll",
    "heteroscedastic": "test_gauss_ll",
    "student_t": "test_student_t_ll",
}

def load_fold_scores(results_dir="results"):
    """One row per (model, fold) pair: log likelihood, discretized log likelhiood, and MAE."""
    rows = []
    for model, ll_col in MODELS.items():
        summary = pd.read_csv(f"{results_dir}/{model}.csv")
        preds = pd.read_csv(f"{results_dir}/{model}_predictions.csv")

        # MAE per fold, from the saved test-set residuals
        mae = preds.groupby("fold")["residual"].apply(lambda r: np.abs(r).mean())

        for _, row in summary.iterrows():
            fold = int(row["fold"])
            rows.append({
                "model": model,
                "fold": fold,
                "ll": row[ll_col],
                "disc_ll": row["test_disc_ll"],
                "mae": mae[fold],
            })
    return pd.DataFrame(rows)


def paired_differences(scores, metric):
    """Per-fold (upgrade - baseline) for one metric. Positive = upgrade better."""
    # one row per fold, one column per model
    wide = scores.pivot(index="fold", columns="model", values=metric)
    return wide[["heteroscedastic", "student_t"]].sub(wide["baseline"], axis=0)


def summarize_differences(scores):
    """Mean gain, standard error, and folds won, for each upgrade and metric."""
    rows = []
    for metric in ["ll", "disc_ll"]:
        diffs = paired_differences(scores, metric)
        for model in diffs.columns:
            d = diffs[model]
            rows.append({
                "model": model,
                "metric": metric,
                "mean_gain": d.mean(),
                # standard error of the mean across the K folds
                "se": d.std(ddof=1) / np.sqrt(len(d)),
                "folds_won": f"{(d > 0).sum()} of {len(d)}",
            })
    return pd.DataFrame(rows)

def plot_paired_gains(scores, path="figures/paired_gains.pdf"):
    """Per-fold gains over the baseline, with mean +/- 1 SE, for both metrics."""
    import os
    import matplotlib.pyplot as plt

    colors = {"heteroscedastic": "#257de0", "student_t": "#f47230"}
    labels = {"heteroscedastic": "Heteroscedastic", "student_t": "Student-t"}
    titles = {"ll": "Heldout log likelihood", "disc_ll": "Discretized log likelihood"}

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), sharey=True)
    for ax, metric in zip(axes, ["ll", "disc_ll"]):
        diffs = paired_differences(scores, metric)

        # zero line = no change from the baseline
        ax.axhline(0, color="#9c9c9c", linestyle="--", linewidth=1, zorder=0)

        for i, model in enumerate(diffs.columns):
            d = diffs[model].to_numpy()
            # one small point per fold, spread slightly so they don't overlap
            jitter = np.linspace(-0.12, 0.12, len(d))
            ax.scatter(i + jitter, d, s=22, color=colors[model], alpha=0.45,
                       edgecolor="white", linewidth=0.8, zorder=2)
            # mean gain with a +/- 1 SE error bar, just to the right of the points
            se = d.std(ddof=1) / np.sqrt(len(d))
            ax.errorbar(i + 0.32, d.mean(), yerr=se, fmt="o", color=colors[model],
                        markersize=7, capsize=4, linewidth=2, zorder=3)

        ax.set_xticks(range(len(diffs.columns)))
        ax.set_xticklabels([labels[m] for m in diffs.columns])
        ax.set_xlim(-0.5, 1.75)
        ax.set_title(titles[metric], fontsize=10)

        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#444444", labelsize=9)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Gain over baseline\n(nats per wine)", fontsize=9)
    axes[0].text(1.75, 0.0008, "baseline", color="#777777", fontsize=8,
                 ha="right", va="bottom")
    fig.tight_layout()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

def per_wine_loglik(results_dir="results"):
    """Each test wine's log density under all three models, plus upgrade gains."""
    from scipy.stats import norm, t as student_t

    key = ["fold", "test_index"]
    base = pd.read_csv(f"{results_dir}/baseline_predictions.csv")
    het = pd.read_csv(f"{results_dir}/heteroscedastic_predictions.csv")
    stu = pd.read_csv(f"{results_dir}/student_t_predictions.csv")

    # the Student-t's degrees of freedom were tuned separately for each fold
    nu_by_fold = pd.read_csv(f"{results_dir}/student_t.csv").set_index("fold")["nu"]

    # log density of each wine's true score under each model's predictive distribution
    base["ll_baseline"] = norm.logpdf(
        base["true_score"], base["predicted_mean"], np.sqrt(base["predicted_var"]))
    het["ll_heteroscedastic"] = norm.logpdf(
        het["true_score"], het["predicted_mean"], np.sqrt(het["predicted_var"]))
    het["var_heteroscedastic"] = het["predicted_var"]
    stu["ll_student_t"] = student_t.logpdf(
        stu["true_score"], df=stu["fold"].map(nu_by_fold),
        loc=stu["predicted_mean"], scale=stu["predicted_scale"])

    # line up the three models wine by wine
    wines = (base[key + ["true_score", "residual", "predicted_var", "ll_baseline"]]
             .rename(columns={"predicted_var": "var_baseline"})
             .merge(het[key + ["ll_heteroscedastic", "var_heteroscedastic"]], on=key)
             .merge(stu[key + ["ll_student_t"]], on=key))

    # positive gain = the upgrade gives that wine's true score higher density
    wines["gain_heteroscedastic"] = wines["ll_heteroscedastic"] - wines["ll_baseline"]
    wines["gain_student_t"] = wines["ll_student_t"] - wines["ll_baseline"]
    return wines


def gains_by_score(wines):
    """Average per-wine gain and predicted variance within each true quality score."""
    return wines.groupby("true_score").agg(
        n=("true_score", "size"),
        gain_heteroscedastic=("gain_heteroscedastic", "mean"),
        gain_student_t=("gain_student_t", "mean"),
        var_baseline=("var_baseline", "mean"),
        var_heteroscedastic=("var_heteroscedastic", "mean"),
    )


def outlier_check(wines):
    """Fold-level results with and without the wine the baseline fits worst."""
    worst = wines["ll_baseline"].idxmin()
    rows = []
    for label, subset in [("all wines", wines), ("without worst wine", wines.drop(worst))]:
        fold_gains = subset.groupby("fold")[["gain_heteroscedastic", "gain_student_t"]].mean()
        rows.append({
            "subset": label,
            "het_mean_gain": fold_gains["gain_heteroscedastic"].mean(),
            "het_folds_won": (fold_gains["gain_heteroscedastic"] > 0).sum(),
            "st_mean_gain": fold_gains["gain_student_t"].mean(),
            "st_folds_won": (fold_gains["gain_student_t"] > 0).sum(),
        })
    return wines.loc[worst], pd.DataFrame(rows)


if __name__ == "__main__":
    scores = load_fold_scores()
    print("== Mean scores per model")
    print(scores.groupby("model")[["ll", "disc_ll", "mae"]].mean().round(4))

    print("\n== Paired gains over the baseline")
    print(summarize_differences(scores).round(4).to_string(index=False))

    plot_paired_gains(scores)
    print("\nsaved figures/paired_gains.pdf")

    wines = per_wine_loglik()
    print("\n== Gains by true quality score")
    print(gains_by_score(wines).round(3).to_string())

    worst, table = outlier_check(wines)
    print("\n== Wine the baseline fits worst")
    print(worst[["fold", "test_index", "true_score", "residual",
                 "ll_baseline", "ll_heteroscedastic", "ll_student_t"]].round(3).to_string())
    print(table.round(4).to_string(index=False))