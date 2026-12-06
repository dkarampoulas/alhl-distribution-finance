import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, t as student_t


def load_nasdaq_log_returns(ticker="^IXIC", start="2005-01-01"):
  """Download historical log-returns for Nasdaq, with fallback if offline."""
  try:
    import yfinance as yf

    df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
    close = df["Close"].squeeze().dropna()
    if len(close) > 200:
      returns = np.log(close / close.shift(1)).dropna().to_numpy(dtype=float)
      return returns, f"Live Yahoo Finance ({ticker}, n={len(returns)})"
  except Exception:
    pass

  # Fallback heavy-tailed asymmetric sample if yfinance is unavailable
  rng = np.random.default_rng(123)
  u = rng.uniform(1e-6, 1.0 - 1e-6, size=3000)
  z = student_t.ppf(u, df=4.0)
  returns = 0.0004 + 0.014 * z - 0.0025 * np.maximum(-z, 0.0)
  return returns, f"Fallback synthetic sample (n={len(returns)})"


def alhl_logpdf(x, mu, sigma, alpha, beta):
  """Numerically stable log-PDF of the ALHL distribution."""
  z = (x - mu) / sigma
  g = alpha * np.arcsinh(z) + beta * np.log1p(z**2)

  # log(F) and log(1 - F) using logaddexp for numerical stability
  log_F = -np.logaddexp(0.0, -g)
  log_1mF = -np.logaddexp(0.0, g)

  dg_dz = alpha / np.sqrt(1.0 + z**2) + (2.0 * beta * z) / (1.0 + z**2)
  if np.any(dg_dz <= 1e-12):
    return np.full_like(x, -1e12, dtype=float)

  return -np.log(sigma) + log_F + log_1mF + np.log(dg_dz)


def fit_alhl_mle(x):
  """Fit ALHL parameters (mu, sigma, alpha, beta) via Maximum Likelihood."""
  mu_init = float(np.median(x))
  mad = float(np.median(np.abs(x - mu_init)))
  sigma_init = max(mad * 1.4826, 1e-4)

  x0 = np.array([mu_init, sigma_init, 2.5, 0.1], dtype=float)

  def neg_loglik(params):
    mu, sigma, alpha, beta = params
    # Enforce domain constraints: sigma > 0, alpha > 0.5, |beta| < 0.49 * alpha
    if sigma <= 1e-8 or alpha <= 0.5:
      return 1e12
    if abs(beta) >= 0.49 * alpha:
      return 1e12

    lp = alhl_logpdf(x, mu, sigma, alpha, beta)
    if not np.all(np.isfinite(lp)):
      return 1e12
    return -float(np.sum(lp))

  bounds = [
      (float(np.min(x)) - 0.1, float(np.max(x)) + 0.1),
      (1e-6, None),
      (0.51, 20.0),
      (-9.5, 9.5),
  ]

  res = minimize(neg_loglik, x0, method="L-BFGS-B", bounds=bounds)
  mu_hat, sigma_hat, alpha_hat, beta_hat = res.x
  ll = -float(res.fun)
  return {
      "model": "ALHL (4 params)",
      "k": 4,
      "ll": ll,
      "params": (mu_hat, sigma_hat, alpha_hat, beta_hat),
  }


def fit_benchmarks(x):
  """Fit Normal and Student-t benchmarks via MLE."""
  results = []

  # 1. Normal (2 params)
  mu_n, sig_n = norm.fit(x)
  ll_n = float(np.sum(norm.logpdf(x, loc=mu_n, scale=sig_n)))
  results.append({"model": "Normal (2 params)", "k": 2, "ll": ll_n})

  # 2. Student-t (3 params)
  df_t, loc_t, scale_t = student_t.fit(x)
  ll_t = float(np.sum(student_t.logpdf(x, df=df_t, loc=loc_t, scale=scale_t)))
  results.append({"model": "Student-t (3 params)", "k": 3, "ll": ll_t})

  return results


def summarize_models(x, alhl_res, bench_res):
  """Compute AIC, BIC, and empirical vs. model 1% left-tail quantile (99% VaR)."""
  n = len(x)
  emp_var99 = float(np.percentile(x, 1.0))

  mu, sigma, alpha, beta = alhl_res["params"]
  # Approximate 1% quantile on fine grid for quick diagnostic
  grid = np.linspace(np.min(x) * 1.5, np.max(x) * 1.5, 50000)
  z_g = (grid - mu) / sigma
  cdf_g = 1.0 / (1.0 + np.exp(-(alpha * np.arcsinh(z_g) + beta * np.log1p(z_g**2))))
  alhl_var99 = float(grid[np.argmin(np.abs(cdf_g - 0.01))])

  rows = []
  for item in [alhl_res] + bench_res:
    k = item["k"]
    ll = item["ll"]
    aic = 2.0 * k - 2.0 * ll
    bic = k * np.log(n) - 2.0 * ll
    rows.append({
        "Model": item["model"],
        "LogLik": round(ll, 2),
        "AIC": round(aic, 2),
        "BIC": round(bic, 2),
    })

  df_out = pd.DataFrame(rows)
  print(df_out.to_string(index=False))
  print("-" * 60)
  print(f"Estimated ALHL params (mu, sigma, alpha, beta): {[round(v, 5) for v in alhl_res['params']]}")
  print(f"Empirical 1% return (99% loss tail): {emp_var99:.5f} | ALHL approx 1%: {alhl_var99:.5f}")


if __name__ == "__main__":
  returns, source = load_nasdaq_log_returns()
  print(f"Data source: {source}")
  print("-" * 60)

  alhl_res = fit_alhl_mle(returns)
  bench_res = fit_benchmarks(returns)
  summarize_models(returns, alhl_res, bench_res)