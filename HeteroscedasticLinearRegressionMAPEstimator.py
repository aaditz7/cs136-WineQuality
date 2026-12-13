import numpy as np
import scipy.stats
from scipy.optimize import minimize


class HeteroscedasticLinearRegressionMAPEstimator():
    """Bayesian linear regression with input-dependent Gaussian noise.

    Model
    -----
    t_n ~ N(w^T phi(x_n), sigma_n^2),   log sigma_n^2 = v^T phi(x_n)
    w_d ~ N(0, 1/alpha),   v_d ~ N(0, 1/alpha_v)   for d = 1..D
    The bias entries w_0 and v_0 are left unpenalized.

    The MAP estimate of (w, v) has no closed form, so it is found with
    L-BFGS starting from the homoscedastic baseline solution.
    """

    def __init__(self, feature_transformer=None, alpha=1.0, alpha_v=1.0,
                 beta=None):
        self.feature_transformer = feature_transformer
        self.alpha = float(alpha)
        self.alpha_v = float(alpha_v)
        self.beta = None if beta is None else float(beta)
        self._validate_parameters()
        self.M = (
            self.feature_transformer.get_feature_size()
            if self.feature_transformer is not None
            and hasattr(self.feature_transformer, "get_feature_size")
            else None
        )

    def _validate_parameters(self):
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and non-negative")
        if not np.isfinite(self.alpha_v) or self.alpha_v < 0:
            raise ValueError("alpha_v must be finite and non-negative")
        if self.beta is not None:
            if not np.isfinite(self.beta) or self.beta <= 0:
                raise ValueError("beta must be finite and positive")

    def _transform(self, x_ND):
        if self.feature_transformer is not None:
            if not hasattr(self.feature_transformer, "transform"):
                raise ValueError("feature_transformer must implement transform")
            phi_NM = self.feature_transformer.transform(x_ND)
        else:
            phi_NM = np.hstack([
                np.ones((x_ND.shape[0], 1)),
                np.asarray(x_ND, dtype=float),
            ])
        return np.asarray(phi_NM, dtype=float)

    def _initial_params(self, phi_NM, t_N):
        """Baseline closed-form MAP weights and a constant log variance."""
        w_ml_M, *_ = np.linalg.lstsq(phi_NM, t_N, rcond=None)
        residual_ml_N = t_N - phi_NM @ w_ml_M
        beta = self.beta
        if beta is None:
            beta = 1.0 / np.mean(residual_ml_N ** 2)

        prior_precision_MM = self.alpha * np.eye(self.M)
        prior_precision_MM[0, 0] = 0.0
        w_init_M = np.linalg.solve(
            prior_precision_MM + beta * phi_NM.T @ phi_NM,
            beta * phi_NM.T @ t_N,
        )

        residual_init_N = t_N - phi_NM @ w_init_M
        v_init_M = np.zeros(self.M)
        v_init_M[0] = np.log(max(np.mean(residual_init_N ** 2), 1e-12))
        return np.r_[w_init_M, v_init_M]

    def _objective(self, params, phi_NM, t_N):
        """Negative log posterior (up to a constant) and its gradient."""
        M = self.M
        w_M = params[:M]
        v_M = params[M:]

        log_var_N = phi_NM @ v_M
        precision_N = np.exp(-log_var_N)
        residual_N = t_N - phi_NM @ w_M
        scaled_sq_N = residual_N ** 2 * precision_N

        nll_N = 0.5 * np.log(2 * np.pi) + 0.5 * log_var_N + 0.5 * scaled_sq_N
        loss = (
            nll_N.sum()
            + 0.5 * self.alpha * np.dot(w_M[1:], w_M[1:])
            + 0.5 * self.alpha_v * np.dot(v_M[1:], v_M[1:])
        )

        grad_w_M = -phi_NM.T @ (residual_N * precision_N)
        grad_w_M[1:] += self.alpha * w_M[1:]
        grad_v_M = 0.5 * phi_NM.T @ (1.0 - scaled_sq_N)
        grad_v_M[1:] += self.alpha_v * v_M[1:]

        return loss, np.r_[grad_w_M, grad_v_M]

    def fit(self, x_ND, t_N):
        """
        Fit the model to the data
        """
        N, D = x_ND.shape
        assert t_N.shape == (N,)

        phi_NM = self._transform(x_ND)
        self.M = phi_NM.shape[1]

        params_init = self._initial_params(phi_NM, t_N)
        result = minimize(
            self._objective,
            params_init,
            args=(phi_NM, t_N),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 5000},
        )

        if not result.success:
            raise RuntimeError(
                f"Heteroscedastic optimization failed: {result.message}"
            )

        self.w_M = result.x[:self.M]
        self.v_M = result.x[self.M:]
        return self

    def predict(self, x_ND):
        phi_NM = self._transform(x_ND)
        return phi_NM @ self.w_M

    def predict_variance(self, x_ND):
        phi_NM = self._transform(x_ND)
        return np.exp(phi_NM @ self.v_M)

    def score(self, x_ND, t_N):
        mean_N = self.predict(x_ND)
        assert t_N.shape == mean_N.shape

        loglik_N = scipy.stats.norm.logpdf(
            t_N,
            loc=mean_N,
            scale=np.sqrt(self.predict_variance(x_ND)),
        )
        return float(loglik_N.mean())

    def get_params(self):
        return {
            "feature_transformer": self.feature_transformer,
            "alpha": self.alpha,
            "alpha_v": self.alpha_v,
            "beta": self.beta,
        }

    def set_params(self, **params):
        if "feature_transformer" in params:
            self.feature_transformer = params["feature_transformer"]
        if "alpha" in params:
            self.alpha = float(params["alpha"])
        if "alpha_v" in params:
            self.alpha_v = float(params["alpha_v"])
        if "beta" in params:
            self.beta = None if params["beta"] is None else float(params["beta"])
        self._validate_parameters()
        return self


# gradient check
if __name__ == "__main__":
    from scipy.optimize import check_grad

    rng = np.random.default_rng(0)
    N, D = 200, 4
    x_ND = rng.normal(size=(N, D))
    true_v = np.r_[-1.0, 0.8, 0.0, 0.0, -0.5]
    phi = np.hstack([np.ones((N, 1)), x_ND])
    t_N = phi @ np.r_[5.0, 1.0, -0.5, 0.0, 0.3] + rng.normal(
        size=N) * np.exp(0.5 * phi @ true_v)

    model = HeteroscedasticLinearRegressionMAPEstimator(alpha=0.1, alpha_v=0.1)
    model.M = D + 1
    params = rng.normal(size=2 * (D + 1))
    err = check_grad(
        lambda p: model._objective(p, phi, t_N)[0],
        lambda p: model._objective(p, phi, t_N)[1],
        params,
    )
    print("gradient check error:", err)

    model.fit(x_ND, t_N)
    print("w:", np.round(model.w_M, 3))
    print("v:", np.round(model.v_M, 3), "(true", true_v, ")")
