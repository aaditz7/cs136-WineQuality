# cs136-WineQuality
CS 136 final project to determine wine quality based on characteristics of white wine.

Run everything in the CS136 class conda environment (`spr_26f_env`).

Run `python baseline.py` to generate the five-fold baseline outputs under `results/`.
The code tunes alpha on the existing validation split, then refits on the combined
fit and validation rows before evaluating the unchanged test fold.

`results/fold_assignments.csv` records the exact fit, validation, and test row
indices for every fold. Reuse these assignments for model comparisons so each
model sees the same data partitions. Row indices refer to the deduplicated
white-wine dataset returned by `load_wine`.


## Upgrade 1: heteroscedastic Gaussian likelihood

Run `python heteroscedastic.py` after `baseline.py`. The model keeps the
baseline's linear mean and Gaussian weight prior but lets the noise depend on
each wine's chemistry, `log sigma_n^2 = v^T phi(x_n)`, with a zero-mean
Gaussian prior of precision `alpha_v` on the non-bias entries of `v`. The MAP
estimate of `(w, v)` is found with L-BFGS (analytic gradients, initialized at
the baseline solution) in `HeteroscedasticLinearRegressionMAPEstimator.py`;
run that file directly to check the gradient and recover a synthetic model.

Each fold reuses the baseline's selected `alpha`, tunes `alpha_v` over
`10^-3 ... 10^3` on the recorded validation split, then refits on the full
outer training fold. The script verifies its splits against
`results/fold_assignments.csv`. Outputs under `results/`:

- `heteroscedastic.csv`: per-fold hyperparameters, predictive variance range, and test (discretized) NLL
- `heteroscedastic_comparison.csv`: paired per-fold differences from the baseline
- `heteroscedastic_by_score.csv`: NLL differences broken down by true quality score
- `heteroscedastic_predictions.csv`, `heteroscedastic_weights.csv` (mean and log-variance coefficients), `heteroscedastic_validation.csv`, `models/heteroscedastic_fold_*.npz`
