import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from data import load_wine, make_folds, get_fold
from evaluate import gaussian_loglik, discretized_loglik, discretized_probs
from HeteroscedasticLinearRegressionMAPEstimator import (
    HeteroscedasticLinearRegressionMAPEstimator,
)


def run_fold(d, alpha, alpha_vs):
    """Tune alpha_v, refit on all outer training rows, then score the test set."""
    valid_scores = []
    for alpha_v in alpha_vs:
        model = HeteroscedasticLinearRegressionMAPEstimator(
            alpha=alpha,
            alpha_v=alpha_v,
        )
        model.fit(d["x_train"], d["t_train"])
        valid_scores.append(model.score(d["x_valid"], d["t_valid"]))

    best_alpha_v = alpha_vs[int(np.argmax(valid_scores))]

    # Refit using fit and validation rows, with statistics from all outer-training rows.
    x_train_raw = np.vstack([d["x_train_raw"], d["x_valid_raw"]])
    t_train = np.concatenate([d["t_train"], d["t_valid"]])
    train_mean = x_train_raw.mean(axis=0)
    train_std = x_train_raw.std(axis=0)
    x_train = (x_train_raw - train_mean) / train_std
    x_test = (d["x_test_raw"] - train_mean) / train_std

    model = HeteroscedasticLinearRegressionMAPEstimator(
        alpha=alpha,
        alpha_v=best_alpha_v,
    )
    model.fit(x_train, t_train)
    mean = model.predict(x_test)
    var = model.predict_variance(x_test)

    return {
        "alpha": alpha,
        "alpha_v": best_alpha_v,
        "mean_noise_var": float(np.mean(var)),
        "min_noise_var": float(np.min(var)),
        "max_noise_var": float(np.max(var)),
        "validation_loglik": valid_scores,
        "test_gauss_ll": gaussian_loglik(d["t_test"], mean, var),
        "test_disc_ll": discretized_loglik(d["t_test"], mean, var),
        "weights": model.w_M,
        "log_var_weights": model.v_M,
        "predicted_mean": mean,
        "predicted_var": var,
        "train_mean": train_mean,
        "train_std": train_std,
        "x_test_raw": d["x_test_raw"],
        "test_idx": d["test_idx"],
        "fit_idx": d["fit_idx"],
        "valid_idx": d["valid_idx"],
        "true_score": d["t_test"],
    }


def save_fold_artifacts(output_dir, fold, result, feature_names):
    """Save a fitted fold and its held-out predictions for notebook use."""
    model_dir = Path(output_dir) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        model_dir / f"heteroscedastic_fold_{fold}.npz",
        weights=result["weights"],
        log_var_weights=result["log_var_weights"],
        train_mean=result["train_mean"],
        train_std=result["train_std"],
        alpha=np.asarray(result["alpha"]),
        alpha_v=np.asarray(result["alpha_v"]),
        feature_names=np.asarray(feature_names),
    )

    binned_probs = discretized_probs(
        result["predicted_mean"],
        result["predicted_var"],
    )
    true_indices = result["true_score"].astype(int)
    true_binned_probs = binned_probs[
        np.arange(len(true_indices)),
        true_indices,
    ]

    prediction_rows = []
    residuals = result["true_score"] - result["predicted_mean"]
    for test_index, true_score, predicted_mean, predicted_var, residual, raw_features, true_binned_prob in zip(
        result["test_idx"],
        result["true_score"],
        result["predicted_mean"],
        result["predicted_var"],
        residuals,
        result["x_test_raw"],
        true_binned_probs,
    ):
        row = {
            "fold": fold,
            "test_index": test_index,
            "true_score": true_score,
            "predicted_mean": predicted_mean,
            "predicted_var": predicted_var,
            "residual": residual,
            "discretized_probability": true_binned_prob,
        }
        row.update({
            feature_name: feature_value
            for feature_name, feature_value in zip(feature_names, raw_features)
        })
        prediction_rows.append(row)
    return prediction_rows


def per_score_comparison(predictions, baseline_predictions):
    """Mean held-out NLL per true quality score, paired with the baseline."""
    merged = predictions.merge(
        baseline_predictions,
        on=["fold", "test_index"],
        suffixes=("", "_baseline"),
    )
    if len(merged) != len(predictions):
        raise RuntimeError("baseline predictions do not cover the same test rows")

    merged["nll"] = -norm.logpdf(
        merged["residual"], scale=np.sqrt(merged["predicted_var"]))
    merged["baseline_nll"] = -norm.logpdf(
        merged["residual_baseline"], scale=np.sqrt(merged["predicted_var_baseline"]))
    merged["disc_nll"] = -np.log(np.maximum(merged["discretized_probability"], 1e-12))
    merged["baseline_disc_nll"] = -np.log(
        np.maximum(merged["discretized_probability_baseline"], 1e-12))

    by_score = merged.groupby("true_score").agg(
        count=("nll", "size"),
        heteroscedastic_nll=("nll", "mean"),
        baseline_nll=("baseline_nll", "mean"),
        heteroscedastic_disc_nll=("disc_nll", "mean"),
        baseline_disc_nll=("baseline_disc_nll", "mean"),
        heteroscedastic_mean_var=("predicted_var", "mean"),
        baseline_mean_var=("predicted_var_baseline", "mean"),
    ).reset_index()
    by_score["nll_delta"] = by_score["heteroscedastic_nll"] - by_score["baseline_nll"]
    by_score["disc_nll_delta"] = (
        by_score["heteroscedastic_disc_nll"] - by_score["baseline_disc_nll"]
    )
    return by_score


if __name__ == "__main__":
    x, t, names = load_wine("winequality-white.csv")
    folds = make_folds(len(t), K=5, seed=0)
    alpha_vs = np.logspace(-3, 3, 13)

    baseline = pd.read_csv("results/baseline.csv")
    if len(baseline) != len(folds):
        raise RuntimeError(
            "baseline.csv must contain one row for each of the five folds"
        )

    # Confirm the splits match the recorded assignments used by the baseline.
    assignments = pd.read_csv("results/fold_assignments.csv")

    rows = []
    prediction_rows = []
    weight_rows = []
    alpha_v_validation_rows = []

    for k in range(len(folds)):
        d = get_fold(x, t, folds, k)
        for role in ("fit", "valid", "test"):
            recorded = assignments.query("fold == @k and role == @role")["row_index"]
            if not np.array_equal(np.sort(recorded.to_numpy()), np.sort(d[f"{role}_idx"])):
                raise RuntimeError(f"fold {k} {role} rows differ from fold_assignments.csv")

        alpha = float(baseline.loc[k, "alpha"])
        result = run_fold(d, alpha, alpha_vs)
        result["fold"] = k
        rows.append(result)

        prediction_rows.extend(
            save_fold_artifacts("results", k, result, names)
        )

        for weight_name, weight, log_var_weight in zip(
            ["intercept", *names],
            result["weights"],
            result["log_var_weights"],
        ):
            weight_rows.append({
                "fold": k,
                "coefficient": weight_name,
                "weight": weight,
                "log_var_weight": log_var_weight,
            })

        for alpha_v, validation_loglik in zip(alpha_vs, result["validation_loglik"]):
            alpha_v_validation_rows.append({
                "fold": k,
                "alpha": alpha,
                "alpha_v": alpha_v,
                "validation_loglik": validation_loglik,
            })

        print(
            f"fold {k}: alpha={alpha:.3g}, alpha_v={result['alpha_v']:.3g}, "
            f"var=[{result['min_noise_var']:.3f}, {result['max_noise_var']:.3f}], "
            f"gauss={result['test_gauss_ll']:.4f}, "
            f"disc={result['test_disc_ll']:.4f}"
        )

    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows)[[
        "fold",
        "alpha",
        "alpha_v",
        "mean_noise_var",
        "min_noise_var",
        "max_noise_var",
        "test_gauss_ll",
        "test_disc_ll",
    ]].copy()
    df["test_gauss_nll"] = -df["test_gauss_ll"]
    df["test_disc_nll"] = -df["test_disc_ll"]
    df.to_csv("results/heteroscedastic.csv", index=False)
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(
        "results/heteroscedastic_predictions.csv",
        index=False,
    )
    pd.DataFrame(weight_rows).to_csv(
        "results/heteroscedastic_weights.csv",
        index=False,
    )
    pd.DataFrame(alpha_v_validation_rows).to_csv(
        "results/heteroscedastic_validation.csv",
        index=False,
    )

    baseline_aligned = baseline.set_index("fold")
    comparison = pd.DataFrame({
        "fold": df["fold"],
        "heteroscedastic_nll": df["test_gauss_nll"].to_numpy(),
        "baseline_nll": -baseline_aligned["test_gauss_ll"].loc[df["fold"]].to_numpy(),
        "heteroscedastic_disc_nll": df["test_disc_nll"].to_numpy(),
        "baseline_disc_nll": -baseline_aligned["test_disc_ll"].loc[df["fold"]].to_numpy(),
    })
    comparison["nll_delta"] = (
        comparison["heteroscedastic_nll"] - comparison["baseline_nll"]
    )
    comparison["disc_nll_delta"] = (
        comparison["heteroscedastic_disc_nll"] - comparison["baseline_disc_nll"]
    )
    comparison.to_csv("results/heteroscedastic_comparison.csv", index=False)

    baseline_predictions = pd.read_csv("results/baseline_predictions.csv")[[
        "fold", "test_index", "residual", "predicted_var", "discretized_probability",
    ]]
    by_score = per_score_comparison(predictions, baseline_predictions)
    by_score.to_csv("results/heteroscedastic_by_score.csv", index=False)

    print("\nHeteroscedastic mean held-out metrics:")
    print(df[["test_gauss_ll", "test_disc_ll"]].mean())
    print("\nPaired difference from baseline (negative favors heteroscedastic):")
    for col in ("nll_delta", "disc_nll_delta"):
        deltas = comparison[col]
        print(f"  {col}: mean={deltas.mean():.4f}, sd={deltas.std(ddof=1):.4f}, "
              f"folds favoring upgrade={int((deltas < 0).sum())}/{len(deltas)}")
    print("\nPer-score breakdown:")
    print(by_score[["true_score", "count", "nll_delta", "disc_nll_delta",
                    "heteroscedastic_mean_var", "baseline_mean_var"]].to_string(index=False))
