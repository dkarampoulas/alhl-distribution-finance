"""Goodness-of-fit benchmark on daily NASDAQ Composite log-returns (^IXIC).

Compares ALHL against Normal, Student-t, Symmetric ALHL (Tadikamalla-Johnson L_U),
Johnson S_U, and Jones-Faddy Skew-t via Log-Likelihood, AIC, BIC, 99% VaR, 99% ES,
Fisher standard errors, and the Likelihood Ratio Test for H_0: beta = 0.
Also generates Figure 2 (figure2_empirical_fit.png).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import jf_skew_t, johnsonsu, norm, t as student_t

from alhl import (
    bowley_skewness,
    cdf as alhl_cdf,
    fit_mle,
    fit_symmetric_mle,
    moors_kurtosis,
    pdf as alhl_pdf,
    ppf as alhl_ppf,
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def load_nasdaq_log_returns(
    ticker: str = "^IXIC", start: str = "2005-01-01", end: str = "2026-12-06"
) -> tuple[np.ndarray, str]:
    """Download historical daily log-returns for NASDAQ Composite."""
    try:
        import yfinance as yf

        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        close = df["Close"].squeeze().dropna()
        if len(close) > 200:
            returns = np.log(close / close.shift(1)).dropna().to_numpy(dtype=float)
            return returns, f"Yahoo Finance ({ticker}, {start} to {end}, n={len(returns)})"
    except Exception:
        pass

    rng = np.random.default_rng(123)
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=3000)
    z = student_t.ppf(u, df=4.0)
    returns = 0.0004 + 0.014 * z - 0.0025 * np.maximum(-z, 0.0)
    return returns, f"Fallback synthetic sample (n={len(returns)})"


def expected_shortfall_from_ppf(ppf_fn, alpha_level: float = 0.01, n_grid: int = 2000) -> float:
    """Compute left-tail Expected Shortfall E[X | X <= F^{-1}(alpha_level)] via midpoint quadrature."""
    u_pts = (np.arange(n_grid, dtype=float) + 0.5) / n_grid * alpha_level
    return float(np.mean(ppf_fn(u_pts)))


def fit_all_models(x: np.ndarray) -> tuple[list[dict], dict]:
    """Fit ALHL and 5 classical symmetric and asymmetric benchmark distributions."""
    models = []

    # 1. Normal (k = 2)
    mu_n, sig_n = norm.fit(x)
    ll_n = float(np.sum(norm.logpdf(x, loc=mu_n, scale=sig_n)))
    models.append({
        "model": "Normal",
        "k": 2,
        "ll": ll_n,
        "var99": float(norm.ppf(0.01, loc=mu_n, scale=sig_n)),
        "es99": expected_shortfall_from_ppf(lambda q: norm.ppf(q, loc=mu_n, scale=sig_n)),
        "pdf_fn": lambda grid, m=mu_n, s=sig_n: norm.pdf(grid, loc=m, scale=s),
        "cdf_fn": lambda grid, m=mu_n, s=sig_n: norm.cdf(grid, loc=m, scale=s),
    })

    # 2. Student-t (k = 3, symmetric polynomial tails)
    df_t, loc_t, scale_t = student_t.fit(x)
    ll_t = float(np.sum(student_t.logpdf(x, df=df_t, loc=loc_t, scale=scale_t)))
    models.append({
        "model": "Student-t",
        "k": 3,
        "ll": ll_t,
        "var99": float(student_t.ppf(0.01, df=df_t, loc=loc_t, scale=scale_t)),
        "es99": expected_shortfall_from_ppf(
            lambda q: student_t.ppf(q, df=df_t, loc=loc_t, scale=scale_t)
        ),
        "pdf_fn": lambda grid, d=df_t, m=loc_t, s=scale_t: student_t.pdf(grid, df=d, loc=m, scale=s),
        "cdf_fn": lambda grid, d=df_t, m=loc_t, s=scale_t: student_t.cdf(grid, df=d, loc=m, scale=s),
    })

    # 3. Symmetric ALHL / Tadikamalla-Johnson L_U (k = 3, beta = 0)
    sym_res = fit_symmetric_mle(x)
    mu_s, sig_s, alp_s, _ = sym_res["params"]
    models.append({
        "model": "Symmetric ALHL (L_U)",
        "k": 3,
        "ll": sym_res["ll"],
        "var99": float(alhl_ppf(0.01, mu_s, sig_s, alp_s, 0.0)),
        "es99": expected_shortfall_from_ppf(lambda q: alhl_ppf(q, mu_s, sig_s, alp_s, 0.0)),
        "pdf_fn": lambda grid, m=mu_s, s=sig_s, a=alp_s: alhl_pdf(grid, m, s, a, 0.0),
        "cdf_fn": lambda grid, m=mu_s, s=sig_s, a=alp_s: alhl_cdf(grid, m, s, a, 0.0),
    })

    # 4. Johnson S_U (k = 4, arcsinh-normal transformation)
    a_su, b_su, loc_su, scale_su = johnsonsu.fit(x)
    ll_su = float(np.sum(johnsonsu.logpdf(x, a_su, b_su, loc=loc_su, scale=scale_su)))
    models.append({
        "model": "Johnson S_U",
        "k": 4,
        "ll": ll_su,
        "var99": float(johnsonsu.ppf(0.01, a_su, b_su, loc=loc_su, scale=scale_su)),
        "es99": expected_shortfall_from_ppf(
            lambda q: johnsonsu.ppf(q, a_su, b_su, loc=loc_su, scale=scale_su)
        ),
        "pdf_fn": lambda grid, a=a_su, b=b_su, m=loc_su, s=scale_su: johnsonsu.pdf(
            grid, a, b, loc=m, scale=s
        ),
        "cdf_fn": lambda grid, a=a_su, b=b_su, m=loc_su, s=scale_su: johnsonsu.cdf(
            grid, a, b, loc=m, scale=s
        ),
    })

    # 5. Jones-Faddy Skew-t (k = 4, incomplete-beta asymmetric t)
    a_jf, b_jf, loc_jf, scale_jf = jf_skew_t.fit(x)
    ll_jf = float(np.sum(jf_skew_t.logpdf(x, a_jf, b_jf, loc=loc_jf, scale=scale_jf)))
    models.append({
        "model": "Jones-Faddy Skew-t",
        "k": 4,
        "ll": ll_jf,
        "var99": float(jf_skew_t.ppf(0.01, a_jf, b_jf, loc=loc_jf, scale=scale_jf)),
        "es99": expected_shortfall_from_ppf(
            lambda q: jf_skew_t.ppf(q, a_jf, b_jf, loc=loc_jf, scale=scale_jf)
        ),
        "pdf_fn": lambda grid, a=a_jf, b=b_jf, m=loc_jf, s=scale_jf: jf_skew_t.pdf(
            grid, a, b, loc=m, scale=s
        ),
        "cdf_fn": lambda grid, a=a_jf, b=b_jf, m=loc_jf, s=scale_jf: jf_skew_t.cdf(
            grid, a, b, loc=m, scale=s
        ),
    })

    # 6. Proposed ALHL (k = 4)
    alhl_res = fit_mle(x, compute_se=True)
    mu_a, sig_a, alp_a, bet_a = alhl_res["params"]
    models.append({
        "model": "ALHL (Proposed)",
        "k": 4,
        "ll": alhl_res["ll"],
        "var99": float(alhl_ppf(0.01, mu_a, sig_a, alp_a, bet_a)),
        "es99": expected_shortfall_from_ppf(lambda q: alhl_ppf(q, mu_a, sig_a, alp_a, bet_a)),
        "pdf_fn": lambda grid, m=mu_a, s=sig_a, a=alp_a, b=bet_a: alhl_pdf(grid, m, s, a, b),
        "cdf_fn": lambda grid, m=mu_a, s=sig_a, a=alp_a, b=bet_a: alhl_cdf(grid, m, s, a, b),
    })

    return models, alhl_res


def plot_empirical_diagnostics(
    x: np.ndarray, models: list[dict], output_path: str = "figure2_empirical_fit.png"
) -> None:
    """Generate 2-panel empirical diagnostic plot on NASDAQ log-returns."""
    model_map = {m["model"]: m for m in models}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    plt.subplots_adjust(wspace=0.26)

    # Panel A: Log-density histogram vs fitted parametric densities
    ax = axes[0]
    counts, edges = np.histogram(x, bins=95, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mask = counts > 0
    ax.semilogy(
        centers[mask],
        counts[mask],
        "o",
        color="#888888",
         alpha=0.55,
        markersize=3.8,
        label="Empirical Histogram",
    )

    grid = np.linspace(float(np.min(x)) * 1.08, float(np.max(x)) * 1.08, 900)
    styles = [
        ("Normal", "#444444", "--", 1.5),
        ("Student-t", "#009E73", "-.", 1.8),
        ("Jones-Faddy Skew-t", "#CC79A7", ":", 1.9),
        ("ALHL (Proposed)", "#D55E00", "-", 2.2),
    ]
    for name, col, ls, lw in styles:
        ax.semilogy(grid, model_map[name]["pdf_fn"](grid), label=name, color=col, linestyle=ls, lw=lw)

    ax.set_ylim(1e-2, 90.0)
    ax.set_title("(a) NASDAQ Log-Return Density (Log Scale)", loc="left")
    ax.set_xlabel("Daily Log-Return r")
    ax.set_ylabel("Density f(r) [log scale]")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="lower center")

    # Panel B: Left-tail cumulative crash probability P(R <= r)
    ax = axes[1]
    x_sorted = np.sort(x)
    n = len(x_sorted)
    emp_cdf = (np.arange(1, n + 1, dtype=float) - 0.5) / n
    left_mask = emp_cdf <= 0.12
    ax.semilogy(
        x_sorted[left_mask],
        emp_cdf[left_mask],
        "o",
        color="#666666",
        alpha=0.5,
        markersize=3.2,
        label="Empirical Left Tail",
    )

    tail_grid = np.linspace(float(x_sorted[0]) * 1.03, float(np.percentile(x, 12.0)), 400)
    for name, col, ls, lw in styles:
        ax.semilogy(
            tail_grid,
            model_map[name]["cdf_fn"](tail_grid),
            label=name,
            color=col,
            linestyle=ls,
            lw=lw,
        )
    ax.axhline(0.01, color="#222222", linestyle=":", lw=1.0, label="1% VaR Level")
    ax.set_ylim(1e-4, 0.2)
    ax.set_title("(b) Left-Tail Crash Calibration P(R <= r)", loc="left")
    ax.set_xlabel("Daily Log-Return r (Loss Tail)")
    ax.set_ylabel("Cumulative Probability F(r)")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="lower right")

    fig.suptitle(
        "Empirical Fit and Left-Tail Calibration on Daily NASDAQ Composite Log-Returns",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved empirical diagnostic figure: {output_path}")


if __name__ == "__main__":
    returns, source = load_nasdaq_log_returns()
    n = len(returns)
    emp_var99 = float(np.percentile(returns, 1.0))
    emp_es99 = float(np.mean(returns[returns <= emp_var99]))

    print(f"Data source: {source}")
    print("-" * 82)

    models, alhl_res = fit_all_models(returns)
    rows = []
    for item in models:
        k = item["k"]
        ll = item["ll"]
        aic = 2.0 * k - 2.0 * ll
        bic = k * np.log(n) - 2.0 * ll
        rows.append({
            "Model": item["model"],
            "k": k,
            "LogLik": round(ll, 2),
            "AIC": round(aic, 2),
            "BIC": round(bic, 2),
            "VaR_99_%": round(item["var99"] * 100.0, 3),
            "ES_99_%": round(item["es99"] * 100.0, 3),
        })

    df_out = pd.DataFrame(rows)
    print(df_out.to_string(index=False))
    print("-" * 82)
    print(f"Empirical 1% tail benchmarks: VaR_99 = {emp_var99*100:.3f}% | ES_99 = {emp_es99*100:.3f}%")

    p_hat = alhl_res["params"]
    se_hat = alhl_res["se"]
    gL, gR = alhl_res["tail_indices"]
    se_gL, se_gR = alhl_res["tail_se"]
    print("\nALHL MLE Parameter Estimates (with Fisher Asymptotic Standard Errors):")
    for name, val, se in zip(["mu", "sigma", "alpha", "beta"], p_hat, se_hat):
        print(f"  {name:5s} = {val: .6f}  (SE = {se:.6f})")
    print(f"  gamma_L = {gL:.4f} (SE = {se_gL:.4f}) | gamma_R = {gR:.4f} (SE = {se_gR:.4f})")
    print(
        f"  LRT for H_0: beta = 0 -> LR = {alhl_res['lrt_beta0_stat']:.4f}, "
        f"p-value = {alhl_res['lrt_beta0_pval']:.4e}"
    )
    print(
        f"  Quantile shape metrics -> Bowley skewness S_B = {bowley_skewness(p_hat[2], p_hat[3]):.4f}, "
        f"Moors kurtosis K_M = {moors_kurtosis(p_hat[2], p_hat[3]):.4f} (Normal K_M = 1.2331)"
    )

    plot_empirical_diagnostics(returns, models)
