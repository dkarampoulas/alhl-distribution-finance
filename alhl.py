"""Core implementation of the Asymmetric Log-Hyperbolic Logistic (ALHL) distribution.

Mathematical formulation:
    F(x; mu, sigma, alpha, beta) = 1 / (1 + exp(-g(z))),   z = (x - mu) / sigma
    g(z; alpha, beta) = alpha * arcsinh(z) + beta * ln(1 + z^2)
with location mu in R, scale sigma > 0, tail-concentration alpha > 0,
and skew-tilt beta in (-alpha/2, alpha/2).

Left and right polynomial tail indices:
    gamma_L = alpha - 2*beta > 0,   gamma_R = alpha + 2*beta > 0.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import comb, expit, logit
from scipy.stats import chi2


def validate_params(sigma: float, alpha: float, beta: float) -> None:
    """Validate ALHL domain constraints: sigma > 0, alpha > 0, |beta| < alpha/2."""
    if sigma <= 0.0:
        raise ValueError(f"Scale parameter sigma must be > 0 (got {sigma}).")
    if alpha <= 0.0:
        raise ValueError(f"Tail parameter alpha must be > 0 (got {alpha}).")
    if abs(beta) >= 0.5 * alpha:
        raise ValueError(
            f"Skew-tilt beta must satisfy |beta| < alpha/2 (got alpha={alpha}, beta={beta})."
        )


def g_kernel(z: np.ndarray | float, alpha: float, beta: float) -> np.ndarray:
    """Evaluate the logarithmic-hyperbolic warping kernel g(z; alpha, beta)."""
    z_arr = np.asarray(z, dtype=float)
    return alpha * np.arcsinh(z_arr) + beta * np.log1p(z_arr**2)


def dg_dz(z: np.ndarray | float, alpha: float, beta: float) -> np.ndarray:
    """Evaluate the strictly positive derivative g'(z; alpha, beta)."""
    z_arr = np.asarray(z, dtype=float)
    one_plus_z2 = 1.0 + z_arr**2
    return alpha / np.sqrt(one_plus_z2) + (2.0 * beta * z_arr) / one_plus_z2


def cdf(
    x: np.ndarray | float,
    mu: float = 0.0,
    sigma: float = 1.0,
    alpha: float = 2.5,
    beta: float = 0.0,
) -> np.ndarray:
    """Evaluate the ALHL cumulative distribution function F(x)."""
    validate_params(sigma, alpha, beta)
    z = (np.asarray(x, dtype=float) - mu) / sigma
    return expit(g_kernel(z, alpha, beta))


def sf(
    x: np.ndarray | float,
    mu: float = 0.0,
    sigma: float = 1.0,
    alpha: float = 2.5,
    beta: float = 0.0,
) -> np.ndarray:
    """Evaluate the numerically stable survival function S(x) = 1 - F(x)."""
    validate_params(sigma, alpha, beta)
    z = (np.asarray(x, dtype=float) - mu) / sigma
    return expit(-g_kernel(z, alpha, beta))


def logpdf(
    x: np.ndarray | float,
    mu: float = 0.0,
    sigma: float = 1.0,
    alpha: float = 2.5,
    beta: float = 0.0,
) -> np.ndarray:
    """Evaluate the numerically stable log-PDF ln f(x)."""
    validate_params(sigma, alpha, beta)
    z = (np.asarray(x, dtype=float) - mu) / sigma
    g = g_kernel(z, alpha, beta)
    log_F = -np.logaddexp(0.0, -g)
    log_1mF = -np.logaddexp(0.0, g)
    dg = dg_dz(z, alpha, beta)
    return -np.log(sigma) + log_F + log_1mF + np.log(dg)


def pdf(
    x: np.ndarray | float,
    mu: float = 0.0,
    sigma: float = 1.0,
    alpha: float = 2.5,
    beta: float = 0.0,
) -> np.ndarray:
    """Evaluate the ALHL probability density function f(x)."""
    return np.exp(logpdf(x, mu, sigma, alpha, beta))


def hazard(
    x: np.ndarray | float,
    mu: float = 0.0,
    sigma: float = 1.0,
    alpha: float = 2.5,
    beta: float = 0.0,
) -> np.ndarray:
    """Evaluate the ALHL hazard rate function h(x) = f(x) / S(x)."""
    validate_params(sigma, alpha, beta)
    z = (np.asarray(x, dtype=float) - mu) / sigma
    F = expit(g_kernel(z, alpha, beta))
    return (1.0 / sigma) * F * dg_dz(z, alpha, beta)


def _log_cosh(u: np.ndarray) -> np.ndarray:
    """Overflow-safe evaluation of ln(cosh(u))."""
    abs_u = np.abs(u)
    return abs_u + np.log1p(np.exp(-2.0 * abs_u)) - np.log(2.0)


def ppf(
    q: np.ndarray | float,
    mu: float = 0.0,
    sigma: float = 1.0,
    alpha: float = 2.5,
    beta: float = 0.0,
    tol: float = 1e-13,
    max_iter: int = 25,
) -> np.ndarray | float:
    """Exact quantile function F^{-1}(q) via Newton-Raphson in hyperbolic coordinates.

    Substituting z = sinh(u) transforms g(z) = eta into:
        tilde_g(u) = alpha * u + 2 * beta * ln(cosh(u)) = eta,
    whose derivative alpha + 2 * beta * tanh(u) is strictly bounded between
    gamma_min = alpha - 2*|beta| > 0 and gamma_max = alpha + 2*|beta|, ensuring
    global quadratic convergence without overflow.
    """
    validate_params(sigma, alpha, beta)
    scalar_input = np.ndim(q) == 0
    q_arr = np.asarray(q, dtype=float)
    if np.any((q_arr <= 0.0) | (q_arr >= 1.0)):
        raise ValueError("Quantile probability q must lie strictly in (0, 1).")

    eta = logit(q_arr)
    if beta == 0.0:
        z = np.sinh(eta / alpha)
        out = mu + sigma * z
        return float(out) if scalar_input else out

    gamma_L = alpha - 2.0 * beta
    gamma_R = alpha + 2.0 * beta

    # Piecewise asymptotic linear warm start blended with central slope at 0
    u_asym = np.where(
        eta >= 0.0,
        (eta + 2.0 * beta * np.log(2.0)) / gamma_R,
        (eta + 2.0 * beta * np.log(2.0)) / gamma_L,
    )
    u = np.where(np.abs(eta) < 1.5 * alpha, eta / alpha, u_asym)

    for _ in range(max_iter):
        val = alpha * u + 2.0 * beta * _log_cosh(u) - eta
        deriv = alpha + 2.0 * beta * np.tanh(u)
        step = val / deriv
        u = u - step
        if np.max(np.abs(step)) <= tol:
            break

    out = mu + sigma * np.sinh(u)
    return float(out) if scalar_input else out


def rvs(
    size: int | tuple[int, ...],
    mu: float = 0.0,
    sigma: float = 1.0,
    alpha: float = 2.5,
    beta: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Generate random variates from ALHL(mu, sigma, alpha, beta)."""
    generator = np.random.default_rng(rng)
    u = generator.uniform(1e-12, 1.0 - 1e-12, size=size)
    return np.asarray(ppf(u, mu=mu, sigma=sigma, alpha=alpha, beta=beta), dtype=float)


def symmetric_variance(sigma: float = 1.0, alpha: float = 2.5) -> float:
    """Exact closed-form variance for symmetric ALHL (beta = 0, alpha > 2) via Euler's reflection formula."""
    validate_params(sigma, alpha, 0.0)
    if alpha <= 2.0:
        return float(np.inf)
    arg = (2.0 * np.pi) / alpha
    return float(0.5 * (sigma**2) * (arg / np.sin(arg) - 1.0))


def symmetric_even_moment(m: int, sigma: float = 1.0, alpha: float = 4.5) -> float:
    """Exact closed-form central moment E[(X - mu)^(2m)] for beta = 0 and alpha > 2m."""
    if m < 1 or int(m) != m:
        raise ValueError("Half-order m must be a positive integer.")
    validate_params(sigma, alpha, 0.0)
    if alpha <= 2.0 * m:
        return float(np.inf)
    total = ((-1.0) ** m) * comb(2 * m, m, exact=False)
    for j in range(m):
        t = (2.0 * m - 2.0 * j) / alpha
        euler_mgf = (np.pi * t) / np.sin(np.pi * t)
        total += 2.0 * ((-1.0) ** j) * comb(2 * m, j, exact=False) * euler_mgf
    return float(((0.5 * sigma) ** (2 * m)) * total)


def bowley_skewness(alpha: float = 2.5, beta: float = 0.0) -> float:
    """Location-scale invariant Bowley-Galton quartile skewness S_B in (-1, 1)."""
    q25, q50, q75 = ppf(np.array([0.25, 0.50, 0.75]), mu=0.0, sigma=1.0, alpha=alpha, beta=beta)
    return float((q75 + q25 - 2.0 * q50) / (q75 - q25))


def moors_kurtosis(alpha: float = 2.5, beta: float = 0.0) -> float:
    """Location-scale invariant Moors octile kurtosis K_M (always finite for |beta| < alpha/2)."""
    octiles = ppf(np.arange(1, 8, dtype=float) / 8.0, mu=0.0, sigma=1.0, alpha=alpha, beta=beta)
    q1, q2, q3, _, q5, q6, q7 = octiles
    return float(((q7 - q5) + (q3 - q1)) / (q6 - q2))


def _loglik_and_score_theta(x: np.ndarray, params: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute total log-likelihood and analytical score vector w.r.t. (mu, sigma, alpha, beta)."""
    mu, sigma, alpha, beta = params
    n = x.size
    z = (x - mu) / sigma
    opz2 = 1.0 + z**2
    sqrt_opz2 = np.sqrt(opz2)
    asinh_z = np.arcsinh(z)
    log_opz2 = np.log1p(z**2)

    g = alpha * asinh_z + beta * log_opz2
    log_F = -np.logaddexp(0.0, -g)
    log_1mF = -np.logaddexp(0.0, g)

    r1 = 1.0 / sqrt_opz2
    r2 = (2.0 * z) / opz2
    gp = alpha * r1 + beta * r2
    if np.any(gp <= 0.0):
        return -np.inf, np.zeros(4, dtype=float)

    ll = float(-n * np.log(sigma) + np.sum(log_F + log_1mF + np.log(gp)))

    # 1 - 2*F(x) = -tanh(g / 2)
    s = -np.tanh(0.5 * g)
    gpp = -alpha * z / (opz2 * sqrt_opz2) + 2.0 * beta * (1.0 - z**2) / (opz2**2)

    dl_dz = s * gp + gpp / gp
    dl_dmu = -np.sum(dl_dz) / sigma
    dl_dsigma = (-n - np.sum(z * dl_dz)) / sigma
    dl_dalpha = np.sum(s * asinh_z + r1 / gp)
    dl_dbeta = np.sum(s * log_opz2 + r2 / gp)

    score = np.array([dl_dmu, dl_dsigma, dl_dalpha, dl_dbeta], dtype=float)
    return ll, score


def fit_symmetric_mle(x: np.ndarray) -> dict:
    """Fit the nested symmetric submodel beta = 0 (Tadikamalla-Johnson L_U)."""
    x_arr = np.asarray(x, dtype=float)
    mu0 = float(np.median(x_arr))
    mad = float(np.median(np.abs(x_arr - mu0)))
    sig0 = max(mad * 1.4826, float(np.std(x_arr)) * 0.5, 1e-5)
    phi0 = np.array([mu0, np.log(sig0), np.log(2.5)], dtype=float)

    def nll_and_grad(phi: np.ndarray) -> tuple[float, np.ndarray]:
        mu, log_sig, log_alpha = phi
        if abs(log_sig) > 30.0 or abs(log_alpha) > 15.0:
            return 1e15, np.zeros(3, dtype=float)
        sigma = float(np.exp(log_sig))
        alpha = float(np.exp(log_alpha))
        ll, score = _loglik_and_score_theta(x_arr, np.array([mu, sigma, alpha, 0.0]))
        if not np.isfinite(ll):
            return 1e15, np.zeros(3, dtype=float)
        grad = -np.array([score[0], sigma * score[1], alpha * score[2]], dtype=float)
        return -ll, grad

    res = minimize(nll_and_grad, phi0, method="BFGS", jac=True)
    mu_hat = float(res.x[0])
    sig_hat = float(np.exp(res.x[1]))
    alpha_hat = float(np.exp(res.x[2]))
    return {
        "model": "Symmetric ALHL / L_U (3 params)",
        "k": 3,
        "ll": -float(res.fun),
        "params": (mu_hat, sig_hat, alpha_hat, 0.0),
        "converged": bool(res.success),
    }


def fit_mle(x: np.ndarray, compute_se: bool = True) -> dict:
    """Fit ALHL(mu, sigma, alpha, beta) via unconstrained smooth reparameterization.

    Uses phi = (mu, ln(sigma), ln(gamma_L), ln(gamma_R)) in R^4 so that
    sigma > 0, gamma_L = alpha - 2*beta > 0, and gamma_R = alpha + 2*beta > 0
    hold strictly and smoothly across R^4 without discontinuous boundary penalties.
    """
    x_arr = np.asarray(x, dtype=float)
    sym_fit = fit_symmetric_mle(x_arr)
    mu_s, sig_s, alpha_s, _ = sym_fit["params"]

    def nll_and_grad(phi: np.ndarray) -> tuple[float, np.ndarray]:
        mu, log_sig, log_gL, log_gR = phi
        if abs(log_sig) > 30.0 or abs(log_gL) > 15.0 or abs(log_gR) > 15.0:
            return 1e15, np.zeros(4, dtype=float)
        sigma = float(np.exp(log_sig))
        gL = float(np.exp(log_gL))
        gR = float(np.exp(log_gR))
        alpha = 0.5 * (gR + gL)
        beta = 0.25 * (gR - gL)

        ll, score = _loglik_and_score_theta(x_arr, np.array([mu, sigma, alpha, beta]))
        if not np.isfinite(ll):
            return 1e15, np.zeros(4, dtype=float)

        d_mu = score[0]
        d_log_sig = sigma * score[1]
        d_log_gL = gL * (0.5 * score[2] - 0.25 * score[3])
        d_log_gR = gR * (0.5 * score[2] + 0.25 * score[3])
        return -ll, -np.array([d_mu, d_log_sig, d_log_gL, d_log_gR], dtype=float)

    # Warm-start from the symmetric MLE plus mild asymmetric perturbations
    starts = [
        np.array([mu_s, np.log(sig_s), np.log(alpha_s), np.log(alpha_s)]),
        np.array([mu_s, np.log(sig_s), np.log(0.85 * alpha_s), np.log(1.15 * alpha_s)]),
        np.array([mu_s, np.log(sig_s), np.log(1.15 * alpha_s), np.log(0.85 * alpha_s)]),
    ]

    best_res = None
    for s0 in starts:
        res = minimize(nll_and_grad, s0, method="BFGS", jac=True)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    mu_hat = float(best_res.x[0])
    sigma_hat = float(np.exp(best_res.x[1]))
    gL_hat = float(np.exp(best_res.x[2]))
    gR_hat = float(np.exp(best_res.x[3]))
    alpha_hat = 0.5 * (gR_hat + gL_hat)
    beta_hat = 0.25 * (gR_hat - gL_hat)
    theta_hat = np.array([mu_hat, sigma_hat, alpha_hat, beta_hat], dtype=float)
    ll_hat = -float(best_res.fun)

    # Likelihood Ratio Test for H_0: beta = 0
    lrt_stat = max(0.0, 2.0 * (ll_hat - sym_fit["ll"]))
    lrt_pval = float(1.0 - chi2.cdf(lrt_stat, df=1))

    out = {
        "model": "ALHL (Proposed, 4 params)",
        "k": 4,
        "ll": ll_hat,
        "params": (mu_hat, sigma_hat, alpha_hat, beta_hat),
        "tail_indices": (gL_hat, gR_hat),
        "sym_ll": sym_fit["ll"],
        "lrt_beta0_stat": lrt_stat,
        "lrt_beta0_pval": lrt_pval,
        "converged": bool(best_res.success),
    }

    if compute_se:
        # Observed Fisher Information via central differences of exact analytical score
        H = np.zeros((4, 4), dtype=float)
        for j in range(4):
            eps = max(1e-6 * abs(theta_hat[j]), 1e-7)
            step_vec = np.zeros(4, dtype=float)
            step_vec[j] = eps
            _, s_plus = _loglik_and_score_theta(x_arr, theta_hat + step_vec)
            _, s_minus = _loglik_and_score_theta(x_arr, theta_hat - step_vec)
            H[:, j] = -(s_plus - s_minus) / (2.0 * eps)
        H = 0.5 * (H + H.T)
        try:
            cov = np.linalg.inv(H)
            diag = np.diag(cov)
            se = np.where(diag > 0.0, np.sqrt(np.maximum(diag, 0.0)), np.nan)
            # Delta method for (gamma_L, gamma_R) = (alpha - 2*beta, alpha + 2*beta)
            J_tail = np.array([[0.0, 0.0, 1.0, -2.0], [0.0, 0.0, 1.0, 2.0]])
            cov_tail = J_tail @ cov @ J_tail.T
            se_tail = np.sqrt(np.maximum(np.diag(cov_tail), 0.0))
        except np.linalg.LinAlgError:
            cov = np.full((4, 4), np.nan)
            se = np.full(4, np.nan)
            se_tail = np.full(2, np.nan)

        out["se"] = tuple(float(v) for v in se)
        out["tail_se"] = tuple(float(v) for v in se_tail)
        out["cov"] = cov

    return out
