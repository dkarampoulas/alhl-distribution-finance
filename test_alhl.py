import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


def g_kernel(z, alpha, beta):
  """Compute the tail-warping kernel g(z; alpha, beta)."""
  return alpha * np.arcsinh(z) + beta * np.log1p(z**2)


def cdf(x, mu=0.0, sigma=1.0, alpha=2.5, beta=0.4):
  """Evaluate the cumulative distribution function (CDF) at x."""
  z = (x - mu) / sigma
  g = g_kernel(z, alpha, beta)
  return 1.0 / (1.0 + np.exp(-g))


def pdf(x, mu=0.0, sigma=1.0, alpha=2.5, beta=0.4):
  """Evaluate the probability density function (PDF) at x."""
  z = (x - mu) / sigma
  F = cdf(x, mu, sigma, alpha, beta)
  dg_dz = alpha / np.sqrt(1.0 + z**2) + (2.0 * beta * z) / (1.0 + z**2)
  return (1.0 / sigma) * F * (1.0 - F) * dg_dz


def rvs(n, mu=0.0, sigma=1.0, alpha=2.5, beta=0.4, seed=None):
  """Generate n random samples using inverse transform and root-finding."""
  rng = np.random.default_rng(seed)
  u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
  logits = np.log(u / (1.0 - u))

  samples = np.empty(n, dtype=float)
  for i, target in enumerate(logits):
    low, high = -10.0, 10.0
    while g_kernel(low, alpha, beta) > target:
      low *= 2.0
    while g_kernel(high, alpha, beta) < target:
      high *= 2.0
    z_root = brentq(lambda z: g_kernel(z, alpha, beta) - target, low, high)
    samples[i] = mu + sigma * z_root

  return samples


if __name__ == "__main__":
  # Parameter setup ensuring |beta| < alpha / 2 (here |0.4| < 1.25)
  mu, sigma, alpha, beta = 0.0, 1.0, 2.5, 0.4

  # Plot theoretical PDF
  x_grid = np.linspace(-8, 8, 500)
  plt.figure(figsize=(8, 4.5))
  plt.plot(
      x_grid, pdf(x_grid, mu, sigma, alpha, beta), label="PDF (alpha=2.5, beta=0.4)"
  )
  plt.title("ALHL Distribution - Probability Density Function")
  plt.xlabel("x")
  plt.ylabel("f(x)")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()

  # Compare simulated samples with theoretical PDF
  data = rvs(5000, mu=mu, sigma=sigma, alpha=alpha, beta=beta, seed=42)
  plt.figure(figsize=(8, 4.5))
  plt.hist(
      data,
      bins=60,
      density=True,
      alpha=0.5,
      label="Simulated Samples (n=5000)",
  )
  plt.plot(
      x_grid, pdf(x_grid, mu, sigma, alpha, beta), linewidth=2, label="Theoretical PDF"
  )
  plt.xlim(-8, 8)
  plt.title("Simulated Sample Histogram vs. Theoretical PDF")
  plt.xlabel("x")
  plt.ylabel("Density")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()