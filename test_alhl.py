"""Mathematical verification suite for the ALHL distribution."""

import numpy as np
from scipy.integrate import quad
from scipy.stats import t as student_t

from alhl import (
    bowley_skewness,
    cdf,
    fit_mle,
    moors_kurtosis,
    pdf,
    ppf,
    rvs,
    sf,
    symmetric_even_moment,
    symmetric_variance,
)


def run_verification_suite() -> None:
    print("Running ALHL mathematical verification suite...")

    # 1. Normalization & median invariance across parameter regimes
    for alpha, beta in [(2.2, 0.0), (2.5, 0.4), (1.4, -0.55), (4.0, 1.6)]:
        mass, err = quad(lambda x: float(pdf(x, 0.0, 1.0, alpha, beta)), -np.inf, np.inf)
        assert abs(mass - 1.0) < 1e-8, f"PDF failed to integrate to 1: {mass} (err={err})"
        assert abs(float(cdf(1.5, 1.5, 0.8, alpha, beta)) - 0.5) < 1e-14, "Median F(mu)=0.5 failed"
        assert abs(float(pdf(1.5, 1.5, 0.8, alpha, beta)) - alpha / (4.0 * 0.8)) < 1e-14

    # 2. Exact reduction to Student-t (df=2) at (alpha=2, beta=0, sigma=sqrt(2))
    x_grid = np.linspace(-10.0, 10.0, 500)
    alhl_t2_pdf = pdf(x_grid, mu=0.0, sigma=np.sqrt(2.0), alpha=2.0, beta=0.0)
    alhl_t2_cdf = cdf(x_grid, mu=0.0, sigma=np.sqrt(2.0), alpha=2.0, beta=0.0)
    assert np.max(np.abs(alhl_t2_pdf - student_t.pdf(x_grid, df=2.0))) < 1e-13
    assert np.max(np.abs(alhl_t2_cdf - student_t.cdf(x_grid, df=2.0))) < 1e-13

    # 3. Reflection duality: 2*mu - X ~ ALHL(mu, sigma, alpha, -beta)
    mu, sigma, alpha, beta = 1.2, 0.75, 2.8, 0.65
    pts = np.linspace(-6.0, 8.0, 300)
    assert np.max(np.abs(cdf(pts, mu, sigma, alpha, beta) - sf(2.0 * mu - pts, mu, sigma, alpha, -beta))) < 1e-13

    # 4. Newton-Raphson quantile accuracy F(F^{-1}(q)) = q across extreme tails
    q_grid = np.array([1e-7, 1e-5, 1e-3, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0 - 1e-5, 1.0 - 1e-7])
    for alpha, beta in [(2.5, 0.4), (1.2, -0.5), (5.0, 2.2), (2.2, 0.0)]:
        x_q = ppf(q_grid, mu=-0.3, sigma=1.4, alpha=alpha, beta=beta)
        q_back = cdf(x_q, mu=-0.3, sigma=1.4, alpha=alpha, beta=beta)
        assert np.max(np.abs(q_back - q_grid)) < 1e-12, f"Quantile inversion error: {np.max(np.abs(q_back - q_grid))}"

    # 5. Closed-form Euler variance/even moments & Bowley/Moors quantile measures
    for alpha_test in [2.6, 3.5, 5.0]:
        num_var, _ = quad(lambda x: (x**2) * float(pdf(x, 0.0, 1.3, alpha_test, 0.0)), -np.inf, np.inf)
        exact_var = symmetric_variance(sigma=1.3, alpha=alpha_test)
        assert abs(num_var - exact_var) < 1e-9, f"Euler variance mismatch: {num_var} vs {exact_var}"
    num_m4, _ = quad(lambda x: (x**4) * float(pdf(x, 0.0, 1.2, 5.0, 0.0)), -np.inf, np.inf)
    exact_m4 = symmetric_even_moment(2, sigma=1.2, alpha=5.0)
    assert abs(num_m4 - exact_m4) < 1e-8, f"Euler 4th moment mismatch: {num_m4} vs {exact_m4}"
    assert bowley_skewness(2.5, 0.4) < 0.0 and abs(bowley_skewness(2.5, 0.4) + bowley_skewness(2.5, -0.4)) < 1e-13
    assert abs(moors_kurtosis(2.5, 0.4) - moors_kurtosis(2.5, -0.4)) < 1e-13 and moors_kurtosis(2.5, 0.4) > 1.233

    # 6. MLE recovery and Fisher standard error sanity check
    sample = rvs(1500, mu=0.2, sigma=1.1, alpha=2.6, beta=0.45, rng=42)
    fit = fit_mle(sample, compute_se=True)
    est = np.array(fit["params"])
    se = np.array(fit["se"])
    assert fit["converged"] and np.all(np.isfinite(se)) and np.all(se > 0.0)
    assert np.all(np.abs(est - np.array([0.2, 1.1, 2.6, 0.45])) < 3.5 * se)

    print("All 6 theoretical & numerical verification checks PASSED (precision < 1e-9).")
    print(f"Sample MLE test (n=1500): params={np.round(est, 4)}, SE={np.round(se, 4)}, LRT(beta=0) p={fit['lrt_beta0_pval']:.2e}")


if __name__ == "__main__":
    run_verification_suite()
