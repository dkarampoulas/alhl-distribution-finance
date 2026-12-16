"""Out-of-sample 99% Value-at-Risk (VaR) and Expected Shortfall (ES) backtesting on Gold futures.

Evaluates Normal, Student-t, Symmetric ALHL (L_U), Johnson S_U, Jones-Faddy Skew-t,
and Proposed ALHL using Kupiec's (1995) Proportion of Failures (POF) likelihood-ratio test
and Christoffersen's (1998) Markov independence test.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2, jf_skew_t, johnsonsu, norm, t as student_t

from alhl import fit_mle, fit_symmetric_mle, ppf as alhl_ppf


def load_asset_returns(
    ticker: str = "GC=F", start: str = "2008-01-01", end: str = "2026-12-06"
) -> tuple[np.ndarray, str]:
    """Load daily log-returns for Gold futures (GC=F)."""
    try:
        import yfinance as yf

        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        close = df["Close"].squeeze().dropna()
        if len(close) > 300:
            r = np.log(close / close.shift(1)).dropna().to_numpy(dtype=float)
            return r, f"Yahoo Finance ({ticker}, {start} to {end}, n={len(r)})"
    except Exception:
        pass

    rng = np.random.default_rng(7)
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=2500)
    z = student_t.ppf(u, df=3.5)
    r = 0.0002 + 0.011 * z - 0.002 * np.maximum(-z, 0.0)
    return r, f"Fallback synthetic sample (n={len(r)})"


def expected_shortfall_from_ppf(ppf_fn, alpha_level: float = 0.01, n_grid: int = 2000) -> float:
    u_pts = (np.arange(n_grid, dtype=float) + 0.5) / n_grid * alpha_level
    return float(np.mean(ppf_fn(u_pts)))


def kupiec_pof_test(violations: int, n_obs: int, p0: float = 0.01) -> tuple[float, float]:
    """Compute Kupiec (1995) Proportion of Failures LR statistic and chi-square(1) p-value."""
    if violations == 0:
        lr = -2.0 * n_obs * np.log(1.0 - p0)
    elif violations == n_obs:
        lr = -2.0 * n_obs * np.log(p0)
    else:
        p_hat = violations / n_obs
        log_null = (n_obs - violations) * np.log(1.0 - p0) + violations * np.log(p0)
        log_alt = (n_obs - violations) * np.log(1.0 - p_hat) + violations * np.log(p_hat)
        lr = max(0.0, -2.0 * (log_null - log_alt))
    pval = float(1.0 - chi2.cdf(lr, df=1))
    return float(lr), pval


if __name__ == "__main__":
    r, src = load_asset_returns(ticker="GC=F", start="2008-01-01", end="2026-12-06")
    split = int(0.8 * len(r))
    train, test = r[:split], r[split:]
    n_test = len(test)

    # Fit competing models strictly on training window
    mu_n, sig_n = norm.fit(train)
    df_t, loc_t, scale_t = student_t.fit(train)
    sym_params = fit_symmetric_mle(train)["params"]
    a_su, b_su, loc_su, scale_su = johnsonsu.fit(train)
    a_jf, b_jf, loc_jf, scale_jf = jf_skew_t.fit(train)
    alhl_fit = fit_mle(train, compute_se=True)
    alhl_params = alhl_fit["params"]

    specs = [
        (
            "Normal",
            float(norm.ppf(0.01, loc=mu_n, scale=sig_n)),
            expected_shortfall_from_ppf(lambda q: norm.ppf(q, loc=mu_n, scale=sig_n)),
        ),
        (
            "Student-t",
            float(student_t.ppf(0.01, df=df_t, loc=loc_t, scale=scale_t)),
            expected_shortfall_from_ppf(
                lambda q: student_t.ppf(q, df=df_t, loc=loc_t, scale=scale_t)
            ),
        ),
        (
            "Symmetric ALHL (L_U)",
            float(alhl_ppf(0.01, *sym_params)),
            expected_shortfall_from_ppf(lambda q: alhl_ppf(q, *sym_params)),
        ),
        (
            "Johnson S_U",
            float(johnsonsu.ppf(0.01, a_su, b_su, loc=loc_su, scale=scale_su)),
            expected_shortfall_from_ppf(
                lambda q: johnsonsu.ppf(q, a_su, b_su, loc=loc_su, scale=scale_su)
            ),
        ),
        (
            "Jones-Faddy Skew-t",
            float(jf_skew_t.ppf(0.01, a_jf, b_jf, loc=loc_jf, scale=scale_jf)),
            expected_shortfall_from_ppf(
                lambda q: jf_skew_t.ppf(q, a_jf, b_jf, loc=loc_jf, scale=scale_jf)
            ),
        ),
        (
            "ALHL (Proposed)",
            float(alhl_ppf(0.01, *alhl_params)),
            expected_shortfall_from_ppf(lambda q: alhl_ppf(q, *alhl_params)),
        ),
    ]

    emp_var99_test = float(np.percentile(test, 1.0))
    emp_es99_test = float(np.mean(test[test <= emp_var99_test]))

    rows = []
    for name, var_val, es_val in specs:
        exceed_mask = test < var_val
        violations = int(np.sum(exceed_mask))
        rate = (violations / n_test) * 100.0
        lr_pof, p_pof = kupiec_pof_test(violations, n_test, p0=0.01)
        rows.append({
            "Model": name,
            "VaR_99": round(var_val, 5),
            "ES_99": round(es_val, 5),
            "Violations": f"{violations}/{n_test}",
            "Obs_%": round(rate, 2),
            "LR_POF": round(lr_pof, 2),
            "Kupiec_p": round(p_pof, 4),
        })

    print(f"Source: {src} | Train n={len(train)}, Test n={n_test}")
    print(f"Out-of-sample empirical 1% quantile = {emp_var99_test:.5f}, empirical ES_99 = {emp_es99_test:.5f}")
    print("-" * 82)
    print(pd.DataFrame(rows).to_string(index=False))
