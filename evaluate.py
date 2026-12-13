import numpy as np
from scipy.stats import norm, t as student_t


def gaussian_loglik(t, mean, var):
    """Average Gaussian log density of true scores t.

    mean, var : 1D arrays (one predictive mean / variance per example)
    """
    return np.mean(norm.logpdf(t, loc=mean, scale=np.sqrt(var)))


def discretized_probs(mean, var, min_score=0, max_score=10):
    """Turn each predictive Gaussian into probabilities over integer scores.

    Returns a 2D array of shape (N, number of scores); each row sums to 1.
    """
    scores = np.arange(min_score, max_score + 1)

    # bin edges at half-points; end bins extend to cover the tails
    lower = scores - 0.5
    upper = scores + 0.5
    lower[0] = -np.inf
    upper[-1] = np.inf

    # column vectors so each example broadcasts across all bins
    m = np.asarray(mean)[:, None]
    sd = np.sqrt(var)[:, None]

    # probability mass inside each bin
    return norm.cdf((upper - m) / sd) - norm.cdf((lower - m) / sd)


def discretized_loglik(t, mean, var, min_score=0, max_score=10, eps=1e-12):
    """Average log probability of true integer scores t under the discretized Gaussian."""
    probs = discretized_probs(mean, var, min_score, max_score)

    # pick out each example's probability for its true score
    idx = (np.asarray(t) - min_score).astype(int)
    p_true = probs[np.arange(len(idx)), idx]

    # floor at eps to avoid log(0) for extremely unlikely scores
    return np.mean(np.log(np.maximum(p_true, eps)))


def student_t_loglik(t, mean, scale, nu):
    """Average Student-t log density of true scores t."""
    return np.mean(student_t.logpdf(
        t,
        df=nu,
        loc=mean,
        scale=scale,
    ))


def student_t_discretized_probs(
    mean,
    scale,
    nu,
    min_score=0,
    max_score=10,
):
    """Turn each predictive Student-t into probabilities over integer scores."""
    scores = np.arange(min_score, max_score + 1)
    lower = scores - 0.5
    upper = scores + 0.5
    lower[0] = -np.inf
    upper[-1] = np.inf

    m = np.asarray(mean)[:, None]
    s = np.asarray(scale)
    if s.ndim == 0:
        s = np.full(len(mean), float(s))
    s = s[:, None]

    return (
        student_t.cdf((upper - m) / s, df=nu)
        - student_t.cdf((lower - m) / s, df=nu)
    )


def student_t_discretized_loglik(
    t_true,
    mean,
    scale,
    nu,
    min_score=0,
    max_score=10,
    eps=1e-12,
):
    """Average log probability of true integer scores under a Student-t."""
    probs = student_t_discretized_probs(
        mean,
        scale,
        nu,
        min_score,
        max_score,
    )
    idx = (np.asarray(t_true) - min_score).astype(int)
    p_true = probs[np.arange(len(idx)), idx]
    return np.mean(np.log(np.maximum(p_true, eps)))

# testing
if __name__ == "__main__":
    from data import load_wine, make_folds, get_fold

    x, t, names = load_wine("winequality-white.csv")
    folds = make_folds(len(t), K=5, seed=0)
    d = get_fold(x, t, folds, k=0)

    # trivial model: same prediction for every test wine
    n_test = len(d["t_test"])
    mean = np.full(n_test, d["t_train"].mean())
    var = np.full(n_test, d["t_train"].var())

    print("Gaussian loglik:   ", gaussian_loglik(d["t_test"], mean, var))
    print("Discretized loglik:", discretized_loglik(d["t_test"], mean, var))
    print("rows sum to 1:", np.allclose(discretized_probs(mean, var).sum(axis=1), 1))