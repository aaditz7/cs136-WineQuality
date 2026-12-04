import os

import numpy as np
import pandas as pd

from data import load_wine, make_folds, get_fold
from evaluate import gaussian_loglik, discretized_loglik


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
    """Tune alpha on the validation set, then score the test set."""
    beta = estimate_beta(d["x_train"], d["t_train"])

    # validation log likelihood for each candidate alpha
    valid_scores = []
    for alpha in alphas:
        w = fit_map(d["x_train"], d["t_train"], alpha, beta)
        mean, var = predict(d["x_valid"], w, beta)
        valid_scores.append(gaussian_loglik(d["t_valid"], mean, var))
    best_alpha = alphas[int(np.argmax(valid_scores))]

    # refit with the best alpha and score on the test set
    w = fit_map(d["x_train"], d["t_train"], best_alpha, beta)
    mean, var = predict(d["x_test"], w, beta)
    return {
        "alpha": best_alpha,
        "noise_var": 1.0 / beta,
        "test_gauss_ll": gaussian_loglik(d["t_test"], mean, var),
        "test_disc_ll": discretized_loglik(d["t_test"], mean, var),
    }


if __name__ == "__main__":
    x, t, names = load_wine("winequality-white.csv")
    folds = make_folds(len(t), K=5, seed=0)
    alphas = np.logspace(-3, 3, 13)

    rows = []
    for k in range(len(folds)):
        d = get_fold(x, t, folds, k)
        result = run_fold(d, alphas)
        result["fold"] = k
        rows.append(result)
        print(f"fold {k}: alpha={result['alpha']:.3g}, "
              f"gauss={result['test_gauss_ll']:.4f}, disc={result['test_disc_ll']:.4f}")

    # save per-fold results for the paired comparison later
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows)[["fold", "alpha", "noise_var", "test_gauss_ll", "test_disc_ll"]]
    df.to_csv("results/baseline.csv", index=False)
    print(df[["test_gauss_ll", "test_disc_ll"]].mean())