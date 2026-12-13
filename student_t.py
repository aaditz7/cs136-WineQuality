import os
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_wine, make_folds, get_fold
from evaluate import (
    student_t_loglik,
    student_t_discretized_loglik,
    student_t_discretized_probs,
)
from StudentTLinearRegressionMAPEstimator import (
    StudentTLinearRegressionMAPEstimator,
)


def add_bias(x):
    return np.hstack([np.ones((x.shape[0], 1)), x])


def fit_map(x, t, alpha, beta):
    phi = add_bias(x)
    M = phi.shape[1]
    Lam = alpha * np.eye(M)
    Lam[0, 0] = 0.0
    return np.linalg.solve(
        Lam + beta * phi.T @ phi,
        beta * phi.T @ t,
    )


def estimate_beta(x, t):
    phi = add_bias(x)
    w_ml, *_ = np.linalg.lstsq(phi, t, rcond=None)
    residuals = t - phi @ w_ml
    return 1.0 / np.mean(residuals ** 2)


def run_fold(d, alpha, nus):
    valid_scores = []
    for nu in nus:
        model = StudentTLinearRegressionMAPEstimator(
            alpha=alpha,
            nu=nu,
        )
        model.fit(d["x_train"], d["t_train"])
        valid_scores.append(model.score(d["x_valid"], d["t_valid"]))

    best_nu = nus[int(np.argmax(valid_scores))]

    x_train_raw = np.vstack([d["x_train_raw"], d["x_valid_raw"]])
    t_train = np.concatenate([d["t_train"], d["t_valid"]])
    train_mean = x_train_raw.mean(axis=0)
    train_std = x_train_raw.std(axis=0)
    x_train = (x_train_raw - train_mean) / train_std
    x_test = (d["x_test_raw"] - train_mean) / train_std

    model = StudentTLinearRegressionMAPEstimator(
        alpha=alpha,
        nu=best_nu,
    )
    model.fit(x_train, t_train)
    mean = model.predict(x_test)
    scale = model.scale

    test_t_loglik = student_t_loglik(d["t_test"], mean, scale, best_nu)
    test_disc_loglik = student_t_discretized_loglik(
        d["t_test"],
        mean,
        scale,
        best_nu,
    )

    return {
        "alpha": alpha,
        "nu": best_nu,
        "scale": scale,
        "validation_loglik": valid_scores,
        "test_student_t_ll": test_t_loglik,
        "test_disc_ll": test_disc_loglik,
        "weights": model.w_M,
        "predicted_mean": mean,
        "predicted_scale": np.full(mean.shape, scale),
        "train_mean": train_mean,
        "train_std": train_std,
        "x_test_raw": d["x_test_raw"],
        "test_idx": d["test_idx"],
        "fit_idx": d["fit_idx"],
        "valid_idx": d["valid_idx"],
        "true_score": d["t_test"],
    }


def save_fold_artifacts(output_dir, fold, result, feature_names):
    model_dir = Path(output_dir) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        model_dir / f"student_t_fold_{fold}.npz",
        weights=result["weights"],
        train_mean=result["train_mean"],
        train_std=result["train_std"],
        alpha=np.asarray(result["alpha"]),
        nu=np.asarray(result["nu"]),
        scale=np.asarray(result["scale"]),
        feature_names=np.asarray(feature_names),
    )

    binned_probs = student_t_discretized_probs(
        result["predicted_mean"],
        result["predicted_scale"],
        result["nu"],
    )
    true_indices = result["true_score"].astype(int)
    true_binned_probs = binned_probs[
        np.arange(len(true_indices)),
        true_indices,
    ]

    prediction_rows = []
    residuals = result["true_score"] - result["predicted_mean"]
    for test_index, true_score, predicted_mean, predicted_scale, residual, raw_features, true_binned_prob in zip(
        result["test_idx"],
        result["true_score"],
        result["predicted_mean"],
        result["predicted_scale"],
        residuals,
        result["x_test_raw"],
        true_binned_probs,
    ):
        row = {
            "fold": fold,
            "test_index": test_index,
            "true_score": true_score,
            "predicted_mean": predicted_mean,
            "predicted_scale": predicted_scale,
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
    nus = np.asarray([1, 2, 3, 5, 10, 20, 30, 50, 100], dtype=float)

    baseline = pd.read_csv("results/baseline.csv")
    if len(baseline) != len(folds):
        raise RuntimeError(
            "baseline.csv must contain one row for each of the five folds"
        )

    rows = []
    prediction_rows = []
    weight_rows = []
    nu_validation_rows = []

    for k in range(len(folds)):
        d = get_fold(x, t, folds, k)
        alpha = float(baseline.loc[k, "alpha"])
        result = run_fold(d, alpha, nus)
        result["fold"] = k
        rows.append(result)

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

        for nu, validation_loglik in zip(nus, result["validation_loglik"]):
            nu_validation_rows.append({
                "fold": k,
                "alpha": alpha,
                "nu": nu,
                "validation_loglik": validation_loglik,
            })

        print(
            f"fold {k}: alpha={alpha:.3g}, nu={result['nu']:g}, "
            f"scale={result['scale']:.4f}, "
            f"student_t={result['test_student_t_ll']:.4f}, "
            f"disc={result['test_disc_ll']:.4f}"
        )

    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows)[[
        "fold",
        "alpha",
        "nu",
        "scale",
        "test_student_t_ll",
        "test_disc_ll",
    ]].copy()
    df["test_student_t_nll"] = -df["test_student_t_ll"]
    df["test_disc_nll"] = -df["test_disc_ll"]
    df.to_csv("results/student_t.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        "results/student_t_predictions.csv",
        index=False,
    )
    pd.DataFrame(weight_rows).to_csv(
        "results/student_t_weights.csv",
        index=False,
    )
    pd.DataFrame(nu_validation_rows).to_csv(
        "results/student_t_validation.csv",
        index=False,
    )

    baseline_aligned = baseline.set_index("fold")
    df_aligned = df.set_index("fold")
    comparison = pd.DataFrame({
        "fold": df["fold"],
        "student_t_nll": df["test_student_t_nll"].to_numpy(),
        "baseline_nll": -baseline_aligned["test_gauss_ll"].loc[df["fold"]].to_numpy(),
        "student_t_disc_nll": df["test_disc_nll"].to_numpy(),
        "baseline_disc_nll": -baseline_aligned["test_disc_ll"].loc[df["fold"]].to_numpy(),
    })
    comparison["nll_delta"] = (
        comparison["student_t_nll"] - comparison["baseline_nll"]
    )
    comparison["disc_nll_delta"] = (
        comparison["student_t_disc_nll"] - comparison["baseline_disc_nll"]
    )
    comparison.to_csv("results/student_t_comparison.csv", index=False)

    print("\nStudent-t mean held-out metrics:")
    print(df[["test_student_t_ll", "test_disc_ll"]].mean())
