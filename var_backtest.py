import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, t as student_t


def load_asset_returns(ticker="GC=F", start="2008-01-01"):
  """Load daily log-returns for a financial asset (default: Gold futures GC=F)."""
  try:
    import yfinance as yf

    df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
    close = df["Close"].squeeze().dropna()
    if len(close) > 300:
      r = np.log(close / close.shift(1)).dropna().to_numpy(dtype=float)
      return r, f"Yahoo Finance ({ticker}, n={len(r)})"
  except Exception:
    pass

  # Fallback sample with asymmetric left-tail shocks
  rng = np.random.default_rng(7)
  u = rng.uniform(1e-6, 1.0 - 1e-6, size=2500)
  z = student_t.ppf(u, df=3.5)
  r = 0.0002 + 0.011 * z - 0.002 * np.maximum(-z, 0.0)
  return r, f"Fallback synthetic sample (n={len(r)})"


def alhl_logpdf(x, mu, sigma, alpha, beta):
  z = (x - mu) / sigma
  g = alpha * np.arcsinh(z) + beta * np.log1p(z**2)
  log_F = -np.logaddexp(0.0, -g)
  log_1mF = -np.logaddexp(0.0, g)
  dg_dz = alpha / np.sqrt(1.0 + z**2) + (2.0 * beta * z) / (1.0 + z**2)
  if np.any(dg_dz <= 1e-12):
    return np.full_like(x, -1e12, dtype=float)
  return -np.log(sigma) + log_F + log_1mF + np.log(dg_dz)


def fit_alhl(x):
  mu_init = float(np.median(x))
  sigma_init = max(float(np.median(np.abs(x - mu_init))) * 1.4826, 1e-4)
  x0 = np.array([mu_init, sigma_init, 2.5, 0.1], dtype=float)

  def nll(p):
    mu, sigma, alpha, beta = p
    if sigma <= 1e-8 or alpha <= 0.5 or abs(beta) >= 0.49 * alpha:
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
  res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
  return res.x


def alhl_quantile(q, params, x_ref):
  """Compute quantile q in (0, 1) on a dense reference grid."""
  mu, sigma, alpha, beta = params
  span = max(abs(float(np.min(x_ref))), abs(float(np.max(x_ref)))) * 2.0 + 0.05
  grid = np.linspace(-span, span, 80000)
  z = (grid - mu) / sigma
  g = alpha * np.arcsinh(z) + beta * np.log1p(z**2)
  cdf_vals = 1.0 / (1.0 + np.exp(-g))
  return float(grid[np.argmin(np.abs(cdf_vals - q))])


if __name__ == "__main__":
  r, src = load_asset_returns(ticker="GC=F", start="2008-01-01")
  split = int(0.8 * len(r))
  train, test = r[:split], r[split:]

  # Fit on train set
  alhl_params = fit_alhl(train)
  mu_n, sig_n = norm.fit(train)
  df_t, loc_t, scale_t = student_t.fit(train)

  # 99% VaR threshold (1% left tail: return < VaR_99 means loss exceeds threshold)
  var_alhl = alhl_quantile(0.01, alhl_params, train)
  var_norm = float(norm.ppf(0.01, loc=mu_n, scale=sig_n))
  var_t = float(student_t.ppf(0.01, df=df_t, loc=loc_t, scale=scale_t))

  rows = []
  for name, var_val in [
      ("Normal", var_norm),
      ("Student-t", var_t),
      ("ALHL (Proposed)", var_alhl),
  ]:
    violations = int(np.sum(test < var_val))
    rate = (violations / len(test)) * 100.0
    rows.append({
        "Model": name,
        "VaR_99": round(var_val, 5),
        "Violations": f"{violations}/{len(test)}",
        "Violation_%": round(rate, 2),
        "Target_%": 1.00,
    })

  print(f"Source: {src} | Train n={len(train)}, Test n={len(test)}")
  print("-" * 65)
  print(pd.DataFrame(rows).to_string(index=False))