import matplotlib.pyplot as plt
import numpy as np

# Publication-quality styling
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


def g_kernel(z, alpha, beta):
  return alpha * np.arcsinh(z) + beta * np.log1p(z**2)


def cdf(x, mu=0.0, sigma=1.0, alpha=2.5, beta=0.0):
  z = (x - mu) / sigma
  return 1.0 / (1.0 + np.exp(-g_kernel(z, alpha, beta)))


def pdf(x, mu=0.0, sigma=1.0, alpha=2.5, beta=0.0):
  z = (x - mu) / sigma
  F = cdf(x, mu, sigma, alpha, beta)
  dg_dz = alpha / np.sqrt(1.0 + z**2) + (2.0 * beta * z) / (1.0 + z**2)
  return (1.0 / sigma) * F * (1.0 - F) * dg_dz


def hazard(x, mu=0.0, sigma=1.0, alpha=2.5, beta=0.0):
  z = (x - mu) / sigma
  F = cdf(x, mu, sigma, alpha, beta)
  dg_dz = alpha / np.sqrt(1.0 + z**2) + (2.0 * beta * z) / (1.0 + z**2)
  return (1.0 / sigma) * F * dg_dz


def normal_pdf(x, mu=0.0, sigma=1.0):
  return (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(
      -0.5 * ((x - mu) / sigma) ** 2
  )


if __name__ == "__main__":
  fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
  plt.subplots_adjust(wspace=0.25, hspace=0.32)

  # Colorblind-safe academic palette (Okabe-Ito inspired)
  colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

  # --- Panel A: Asymmetric Skew-Tilt Effect ---
  ax = axes[0, 0]
  x = np.linspace(-6, 6, 600)
  configs_a = [
      (2.2, 0.0, "Symmetric ALHL (α=2.2, β=0.0)", colors[0], "-"),
      (2.2, 0.65, "Left-Heavy / Crash Tilt (α=2.2, β=0.65)", colors[1], "-"),
      (2.2, -0.65, "Right-Heavy / Rally Tilt (α=2.2, β=-0.65)", colors[2], "-"),
  ]
  for a, b, lbl, col, ls in configs_a:
    ax.plot(x, pdf(x, 0, 1, a, b), label=lbl, color=col, linestyle=ls, lw=2.0)
  ax.plot(
      x,
      normal_pdf(x, 0, 1.15),
      label="Standard Normal (Benchmark)",
      color="#444444",
      linestyle="--",
      lw=1.4,
  )
  ax.set_title("(a) Density Shape & Asymmetric Tail Tilt", loc="left")
  ax.set_xlabel("x")
  ax.set_ylabel("Density f(x)")
  ax.grid(True, linestyle=":", alpha=0.45)
  ax.legend(frameon=False, loc="upper right")

  # --- Panel B: Log-Density Tail Decay (Heavy-Tail Proof) ---
  ax = axes[0, 1]
  x_tail = np.linspace(-15, 15, 800)
  configs_b = [
      (1.6, 0.4, "Heavy Tail (α=1.6, β=0.4)", colors[1], "-"),
      (2.5, 0.4, "Moderate Tail (α=2.5, β=0.4)", colors[0], "-"),
      (4.0, 0.4, "Lighter Tail (α=4.0, β=0.4)", colors[2], "-"),
  ]
  for a, b, lbl, col, ls in configs_b:
    ax.semilogy(
        x_tail, pdf(x_tail, 0, 1, a, b), label=lbl, color=col, linestyle=ls, lw=2.0
    )
  ax.semilogy(
      x_tail,
      normal_pdf(x_tail, 0, 1.2),
      label="Gaussian (Exponential Decay)",
      color="#444444",
      linestyle="--",
      lw=1.5,
  )
  ax.set_ylim(1e-7, 1.0)
  ax.set_title("(b) Log-Density Decay: Polynomial vs. Gaussian Tails", loc="left")
  ax.set_xlabel("x")
  ax.set_ylabel("log f(x)")
  ax.grid(True, which="both", linestyle=":", alpha=0.4)
  ax.legend(frameon=False, loc="lower center")

  # --- Panel C: Hazard Rate Function h(x) ---
  ax = axes[1, 0]
  x_haz = np.linspace(-5, 8, 600)
  for a, b, lbl, col, ls in configs_a:
    ax.plot(
        x_haz, hazard(x_haz, 0, 1, a, b), label=lbl, color=col, linestyle=ls, lw=2.0
    )
  ax.set_title("(c) Hazard Rate Function h(x) = f(x) / S(x)", loc="left")
  ax.set_xlabel("x")
  ax.set_ylabel("Hazard Rate h(x)")
  ax.grid(True, linestyle=":", alpha=0.45)
  ax.legend(frameon=False, loc="upper right")

  # --- Panel D: Left vs. Right Tail Index Map (Moment Existence Regions) ---
  ax = axes[1, 1]
  alpha_grid = np.linspace(0.5, 5.0, 300)
  ax.fill_between(
      alpha_grid,
      -alpha_grid / 2.0,
      alpha_grid / 2.0,
      color="#E6F2FA",
      label="Valid Parameter Space (|β| < α/2)",
  )
  # Mean exists: alpha - 2|beta| > 1  => |beta| < (alpha - 1)/2
  a_mean = np.linspace(1.0, 5.0, 200)
  ax.fill_between(
      a_mean,
      -(a_mean - 1.0) / 2.0,
      (a_mean - 1.0) / 2.0,
      color="#B3D9F2",
      label="Finite Mean Region (E|X| < ∞)",
  )
  # Variance exists: alpha - 2|beta| > 2 => |beta| < (alpha - 2)/2
  a_var = np.linspace(2.0, 5.0, 200)
  ax.fill_between(
      a_var,
      -(a_var - 2.0) / 2.0,
      (a_var - 2.0) / 2.0,
      color="#66B2E6",
      label="Finite Variance Region (Var(X) < ∞)",
  )
  ax.plot(alpha_grid, alpha_grid / 2.0, color="#004C80", lw=1.5)
  ax.plot(alpha_grid, -alpha_grid / 2.0, color="#004C80", lw=1.5)
  ax.axhline(0, color="#555555", lw=0.8, linestyle=":")
  ax.set_title("(d) Parameter Space & Moment Existence Regimes", loc="left")
  ax.set_xlabel("Tail Concentration (α)")
  ax.set_ylabel("Skew-Tilt Parameter (β)")
  ax.set_xlim(0.5, 5.0)
  ax.set_ylim(-2.6, 2.6)
  ax.grid(True, linestyle=":", alpha=0.45)
  ax.legend(frameon=False, loc="upper left")

  fig.suptitle(
      "Theoretical Properties of the Asymmetric Log-Hyperbolic Logistic (ALHL) Distribution",
      fontsize=13,
      fontweight="bold",
      y=0.98,
  )

  # Save high-resolution figure for Overleaf
  plt.savefig("figure1_alhl_properties.png", bbox_inches="tight")
  print("Saved high-resolution figure: figure1_alhl_properties.png")
  plt.show()