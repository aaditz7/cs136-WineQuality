import numpy as np
import scipy.stats
from scipy.optimize import minimize
from scipy.special import gammaln


class StudentTLinearRegressionMAPEstimator():

    def __init__(self, feature_transformer=None, alpha=1.0, nu=5.0, beta=None):
        self.feature_transformer = feature_transformer
        self.alpha = float(alpha)
        self.nu = float(nu)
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
        if not np.isfinite(self.nu) or self.nu <= 0:
            raise ValueError("nu must be finite and greater than 0")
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

    def fit(self, x_ND, t_N):
        """
        Fit the model to the data
        """
        N, D = x_ND.shape
        assert t_N.shape == (N,)

        phi_NM = self._transform(x_ND)
        self.M = phi_NM.shape[1]
        alpha = self.alpha

        w_ml_M, *_ = np.linalg.lstsq(phi_NM, t_N, rcond=None)
        residual_ml_N = t_N - phi_NM @ w_ml_M
        beta = self.beta
        if beta is None:
            beta = 1.0 / np.mean(residual_ml_N ** 2)

        prior_precision_MM = alpha * np.eye(self.M)
        prior_precision_MM[0, 0] = 0.0
        precision_MM = (
            prior_precision_MM
            + beta * phi_NM.T @ phi_NM
        )
        w_init_M = np.linalg.solve(
            precision_MM,
            beta * phi_NM.T @ t_N,
        )
        residual_init_N = t_N - phi_NM @ w_init_M
        scale_init = max(np.sqrt(np.mean(residual_init_N ** 2)), 1e-6)

        params_init = np.r_[w_init_M, np.log(scale_init)]

        # Objective function
        nu = self.nu
        alpha = self.alpha
        constant = (
            gammaln(nu / 2) 
            - gammaln((nu + 1) / 2)
            + 0.5 * np.log(nu * np.pi)
        )

        def objective(params):
            w_M = params[:-1]
            log_scale = params[-1]
            scale_sq = np.exp(2 * log_scale)

            residual_N = t_N - phi_NM @ w_M
            residual_sq_N = residual_N**2
            denom_N = nu * scale_sq + residual_sq_N

            nll_N = (
                constant 
                + log_scale
                + 0.5 * (nu + 1) * np.log1p(residual_sq_N / (nu * scale_sq))
            )
            loss = nll_N.sum() + 0.5 * alpha * np.dot(w_M[1:], w_M[1:])

            grad_w_M = -phi_NM.T @ ((nu + 1) * residual_N / denom_N)
            grad_w_M[1:] += alpha * w_M[1:]
            grad_log_scale = N - (nu + 1) * np.sum(residual_sq_N / denom_N)

            return loss, np.r_[grad_w_M, grad_log_scale]

        log_scale_bounds = (np.log(1e-6), np.log(1e6))
        bounds = [(None, None)] * self.M + [log_scale_bounds]
        result = minimize(
            objective,
            params_init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
        )

        if not result.success:
            raise RuntimeError(f"Student-t optimization failed: {result.message}")

        self.w_M = result.x[:-1]
        self.scale = float(np.exp(result.x[-1]))
        return self
            
    def predict(self, x_ND):
        phi_NM = self._transform(x_ND)
        return phi_NM @ self.w_M

    def predict_variance(self, x_ND):
        if self.nu <= 2:
            raise ValueError("predictive variance is undefined for nu <= 2")
        variance = self.scale**2 * self.nu / (self.nu - 2)
        return np.full(x_ND.shape[0], variance)

    def score(self, x_ND, t_N):
        loc_N = self.predict(x_ND)
        assert t_N.shape == loc_N.shape

        loglik_N = scipy.stats.t.logpdf(
            t_N,
            df = self.nu,
            loc = loc_N,
            scale = self.scale
        )
        return float(loglik_N.mean())
    
    def get_params(self):
        return {
            "feature_transformer": self.feature_transformer,
            "alpha": self.alpha,
            "nu": self.nu,
            "beta": self.beta,
        }
    
    def set_params(self, **params):
        if "feature_transformer" in params:
            self.feature_transformer = params["feature_transformer"]
        if "alpha" in params:
            self.alpha = float(params["alpha"])
        if "nu" in params:
            self.nu = float(params["nu"])
        if "beta" in params:
            self.beta = None if params["beta"] is None else float(params["beta"])
        self._validate_parameters()
        return self