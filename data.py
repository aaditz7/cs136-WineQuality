import numpy as np
import pandas as pd


def load_wine(path, drop_duplicates=True):
    """Load the white wine file.

    Returns
    -------
    x : 2D array, shape (N, 11), float
        Physicochemical features.
    t : 1D array, shape (N,), float
        Quality scores.
    feature_names : list of str
    """

    wines = pd.read_csv(path, sep=";")
    if drop_duplicates:
        wines = wines.drop_duplicates()

    # the chemical features
    feature_cols = [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
    ]

    x = wines[feature_cols].to_numpy(dtype=float)
    t = wines["quality"].to_numpy(dtype=float)

    return x, t, feature_cols

def make_folds(N, K=5, seed=0):
    """Randomly split N examples into K cross-validation folds.

    Returns
    -------
    folds : list of K tuples (train_idx, test_idx)
        Each is a 1D int array of row indices. Every row appears
        in exactly one test_idx across the K folds.
    """

    # fixed seed
    rng = np.random.default_rng(seed)
    
    # shuffle row indices 0..N-1, then cut into K nearly equal chunks
    shuffled = rng.permutation(N)
    test_chunks = np.array_split(shuffled, K)

    folds = []
    for k in range(K):
        test_idx = test_chunks[k]
        train_idx = np.concatenate([test_chunks[j] for j in range(K) if j != k])
        folds.append((train_idx, test_idx))
    return folds

def standardize(x_train, *x_others):
    """Standardize features using training-set statistics only.

    Returns the standardized x_train, followed by each array in
    x_others standardized with the same mean and std.
    """
    # per-feature statistics from the training rows only
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)

    # apply the same shift and scale to every array
    return [(x - mean) / std for x in (x_train, *x_others)]

def get_fold(x, t, folds, k, valid_frac=0.2, seed=0):
    """Return standardized train / valid / test arrays for fold k.

    The validation set is carved out of fold k's training rows,
    so test rows are never used for hyperparameter tuning.
    Targets t are left in original quality-score units.
    """
    train_idx, test_idx = folds[k]

    # shuffle this fold's training rows and split off a validation set
    rng = np.random.default_rng(seed + k)
    shuffled = rng.permutation(train_idx)
    n_valid = int(valid_frac * len(shuffled))
    valid_idx, fit_idx = shuffled[:n_valid], shuffled[n_valid:]

    # standardize using fit rows only
    x_train, x_valid, x_test = standardize(x[fit_idx], x[valid_idx], x[test_idx])

    return {
        "x_train": x_train, "t_train": t[fit_idx],
        "x_valid": x_valid, "t_valid": t[valid_idx],
        "x_test": x_test, "t_test": t[test_idx],
        "x_train_raw": x[fit_idx], "x_valid_raw": x[valid_idx],
        "x_test_raw": x[test_idx],
        "fit_idx": fit_idx, "valid_idx": valid_idx, "test_idx": test_idx,
    }

# testing
if __name__ == "__main__":
    x, t, names = load_wine("winequality-white.csv")
    print(x.shape, t.shape, t.dtype)

    folds = make_folds(len(t), K=5, seed=0)
    for k, (train_idx, test_idx) in enumerate(folds):
        overlap = np.intersect1d(train_idx, test_idx).size
        print(f"fold {k}: train {train_idx.size}, test {test_idx.size}, overlap {overlap}")

    all_test = np.concatenate([test_idx for _, test_idx in folds])
    print("every row tested exactly once:", np.array_equal(np.sort(all_test), np.arange(len(t))))

    train_idx, test_idx = folds[0]
    x_tr, x_te = standardize(x[train_idx], x[test_idx])
    print("train means:", np.round(x_tr.mean(axis=0), 3))
    print("train stds: ", np.round(x_tr.std(axis=0), 3))
    print("test means: ", np.round(x_te.mean(axis=0), 3))

    d = get_fold(x, t, folds, k=0)
    for name, arr in d.items():
        print(f"{name}: {arr.shape}")
    total = sum(d[f"t_{s}"].size for s in ("train", "valid", "test"))
    print("rows add up:", total == len(t))



