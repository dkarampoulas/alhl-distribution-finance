import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize


def g_kernel(z, alpha, beta):
  return alpha * np.arcsinh(z) + beta * np.log1p(z**2)


def sample_alhl(n, mu, sigma, alpha, beta, rng):
  u = rng.uniform(1e-10, 1.0 - 1e-10, size=n)
  logits = np.log(u / (1.0 - u))
  out = np.empty(n, dtype=float)
  for i, target in enumerate(logits):
    low, high = -10.0, 10.0
    while g_kernel(low, alpha, beta) > target:
      low *= 2.0
    while g_kernel(high, alpha, beta) < target:
      high *= 2.0
    out[i] = mu + sigma * brentq(
        lambda z: g_kernel(z, alpha, beta) - target, low, high
    )
  return out


def alhl_logpdf(x, mu, sigma, alpha, beta):
  z = (x - mu) / sigma
  g = g_kernel(z, alpha, beta)
  log_F = -np.logaddexp(0.0, -g)
  log_1mF = -np.logaddexp(0.0, g)
  dg_dz = alpha / np.sqrt(1.0 + z**2) + (2.0 * beta * z) / (1.0 + z**2)
  if np.any(dg_dz <= 1e-12):
    return np.full_like(x, -1e12, dtype=float)
  return -np.log(sigma) + log_F + log_1mF + np.log(dg_dz)


def fit_alhl(x):
  mu_init = float(np.median(x))
  sigma_init = max(float(np.median(np.abs(x - mu_init))) * 1.4826, 1e-3)
  x0 = np.array([mu_init, sigma_init, 2.5, 0.2], dtype=float)

  def nll(p):
    mu, sigma, alpha, beta = p
    if sigma <= 1e-6 or alpha <= 0.5 or abs(beta) >= 0.49 * alpha:
      return 1e12
    lp = alhl_logpdf(x, mu, sigma, alpha, beta)
    if not np.all(np.isfinite(lp)):
      return 1e12
    return -float(np.sum(lp))

  bounds = [(-10.0, 10.0), (1e-4, 20.0), (0.51, 20.0), (-9.5, 9.5)]
  res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
  return res.x


if __name__ == "__main__":
  true_params = np.array([0.0, 1.0, 2.5, 0.4])
  param_names = ["mu", "sigma", "alpha", "beta"]
  rng = np.random.default_rng(2026)
  reps = 200

  for n in [250, 1000]:
    estimates = np.zeros((reps, 4))
    for r in range(reps):
      sample = sample_alhl(n, *true_params, rng)
      estimates[r] = fit_alhl(sample)

    mean_est = np.mean(estimates, axis=0)
    bias = mean_est - true_params
    rmse = np.sqrt(np.mean((estimates - true_params) ** 2, axis=0))

    df = pd.DataFrame({
        "Param": param_names,
        "True": true_params,
        "Mean_Est": np.round(mean_est, 4),
        "Bias": np.round(bias, 4),
        "RMSE": np.round(rmse, 4),
    })
    print(f"\n=== Monte Carlo Simulation (n={n}, replications={reps}) ===")
    print(df.to_string(index=False))