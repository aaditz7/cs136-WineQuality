import os
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_wine, make_folds, get_fold
from evaluate import gaussian_loglik, discretized_loglik, discretized_probs


def add_bias(x):
    """Prepend a column of ones so the first weight is the bias."""
    return np.hstack([np.ones((x.shape[0], 1)), x])


def estimate_beta(x, t):
    """ML noise precision: 1 / mean squared residual of a least-squares fit."""
    Phi = add_bias(x)
    w_ml, *_ = np.linalg.lstsq(Phi, t, rcond=None)
    residuals = t - Phi @ w_ml
    return 1.0 / np.mean(residuals ** 2)


def fit_map(x, t, alpha, beta):
    """Closed-form MAP weights with prior precision alpha on feature weights."""
    Phi = add_bias(x)
    M = Phi.shape[1]

    # prior precision matrix; bias (index 0) is left unpenalized
    Lam = alpha * np.eye(M)
    Lam[0, 0] = 0.0

    # solve (Lam + beta Phi^T Phi) w = beta Phi^T t
    A = Lam + beta * Phi.T @ Phi
    return np.linalg.solve(A, beta * Phi.T @ t)


def predict(x, w, beta):
    """Plug-in predictive mean and variance for each example."""
    mean = add_bias(x) @ w
    var = np.full(mean.shape, 1.0 / beta)
    return mean, var


def run_fold(d, alphas):
    """Tune alpha, refit on all outer training rows, then score the test set."""
    beta = estimate_beta(d["x_train"], d["t_train"])

    # validation log likelihood for each candidate alpha
    valid_scores = []
    for alpha in alphas:
        w = fit_map(d["x_train"], d["t_train"], alpha, beta)
        mean, var = predict(d["x_valid"], w, beta)
        valid_scores.append(gaussian_loglik(d["t_valid"], mean, var))
    best_alpha = alphas[int(np.argmax(valid_scores))]

    # Refit using fit and validation rows, with statistics from all outer-training rows.
    x_train_raw = np.vstack([d["x_train_raw"], d["x_valid_raw"]])
    t_train = np.concatenate([d["t_train"], d["t_valid"]])
    train_mean = x_train_raw.mean(axis=0)
    train_std = x_train_raw.std(axis=0)
    x_train = (x_train_raw - train_mean) / train_std
    x_test = (d["x_test_raw"] - train_mean) / train_std
    beta = estimate_beta(x_train, t_train)
    w = fit_map(x_train, t_train, best_alpha, beta)
    mean, var = predict(x_test, w, beta)

    return {
        "alpha": best_alpha,
        "noise_var": 1.0 / beta,
        "test_gauss_ll": gaussian_loglik(d["t_test"], mean, var),
        "test_disc_ll": discretized_loglik(d["t_test"], mean, var),
        "weights": w,
        "predicted_mean": mean,
        "predicted_var": var,
        "x_test_raw": d["x_test_raw"],
        "train_mean": train_mean,
        "train_std": train_std,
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
        model_dir / f"baseline_fold_{fold}.npz",
        weights=result["weights"],
        train_mean=result["train_mean"],
        train_std=result["train_std"],
        alpha=np.asarray(result["alpha"]),
        noise_var=np.asarray(result["noise_var"]),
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


if __name__ == "__main__":
    x, t, names = load_wine("winequality-white.csv")
    folds = make_folds(len(t), K=5, seed=0)
    alphas = np.logspace(-3, 3, 13)

    rows = []
    prediction_rows = []
    weight_rows = []
    split_rows = []
    for k in range(len(folds)):
        d = get_fold(x, t, folds, k)
        result = run_fold(d, alphas)
        result["fold"] = k
        rows.append(result)
        for role in ("fit", "valid", "test"):
            indices = d[f"{role}_idx"]
            split_rows.extend({
                "fold": k,
                "row_index": int(index),
                "role": role,
            } for index in indices)

        prediction_rows.extend(
            save_fold_artifacts("results", k, result, names)
        )

        for weight_name, weight in zip(
            ["intercept", *names],
            result["weights"],
        ):
            weight_rows.append({
                "fold": k,
                "coefficient": weight_name,
                "weight": weight,
            })

        print(f"fold {k}: alpha={result['alpha']:.3g}, "
              f"gauss={result['test_gauss_ll']:.4f}, disc={result['test_disc_ll']:.4f}")

    # Save per-fold summary, held-out predictions, and fitted weights.
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows)[["fold", "alpha", "noise_var", "test_gauss_ll", "test_disc_ll"]].copy()
    df["test_gauss_nll"] = -df["test_gauss_ll"]
    df["test_disc_nll"] = -df["test_disc_ll"]
    df.to_csv("results/baseline.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        "results/baseline_predictions.csv",
        index=False,
    )
    pd.DataFrame(weight_rows).to_csv(
        "results/baseline_weights.csv",
        index=False,
    )
    pd.DataFrame(split_rows).to_csv(
        "results/fold_assignments.csv",
        index=False,
    )

    print(df[["test_gauss_ll", "test_disc_ll"]].mean())
