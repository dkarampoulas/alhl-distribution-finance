"""Generate Figure 1: Theoretical properties of the ALHL distribution."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from alhl import hazard, pdf

# Publication-quality academic styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def generate_figure1(output_path: str = "figure1_alhl_properties.png") -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4))
    plt.subplots_adjust(wspace=0.25, hspace=0.33)

    # Colorblind-safe Okabe-Ito academic palette
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

    # --- Panel A: Density Shape, Median Invariance & Asymmetric Tail Tilt ---
    ax = axes[0, 0]
    x = np.linspace(-6.0, 6.0, 700)
    configs_a = [
        (2.2, 0.0, r"Symmetric ALHL / $L_U$ ($\alpha=2.2, \beta=0.0$)", colors[0], "-"),
        (2.2, 0.65, r"Left-Heavy Tilt ($\alpha=2.2, \beta=+0.65$)", colors[1], "-"),
        (2.2, -0.65, r"Right-Heavy Tilt ($\alpha=2.2, \beta=-0.65$)", colors[2], "-"),
    ]
    for a, b, lbl, col, ls in configs_a:
        ax.plot(x, pdf(x, 0.0, 1.0, a, b), label=lbl, color=col, linestyle=ls, lw=2.0)

    # Exact Standard Normal N(0, 1) benchmark (f(0) = 1/sqrt(2*pi) ≈ 0.3989)
    ax.plot(
        x,
        norm.pdf(x, loc=0.0, scale=1.0),
        label=r"Standard Normal $\mathcal{N}(0, 1)$",
        color="#444444",
        linestyle="--",
        lw=1.5,
    )
    # Highlight invariant median point (0, alpha / 4) = (0, 0.55)
    ax.scatter([0.0], [2.2 / 4.0], color="#222222", s=26, zorder=5)
    ax.set_title("(a) Density Shape & Asymmetric Tail Tilt", loc="left")
    ax.set_xlabel("x")
    ax.set_ylabel("Density f(x)")
    ax.set_ylim(0.0, 0.84)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper right", fontsize=7.9)

    # --- Panel B: Log-Density Tail Decay (Polynomial vs. Gaussian Tails) ---
    ax = axes[0, 1]
    x_tail = np.linspace(-15.0, 15.0, 900)
    configs_b = [
        (1.6, 0.4, r"Heavy Tail ($\alpha=1.6, \beta=0.4$)", colors[1], "-"),
        (2.5, 0.4, r"Moderate Tail ($\alpha=2.5, \beta=0.4$)", colors[0], "-"),
        (4.0, 0.4, r"Lighter Tail ($\alpha=4.0, \beta=0.4$)", colors[2], "-"),
    ]
    for a, b, lbl, col, ls in configs_b:
        ax.semilogy(
            x_tail, pdf(x_tail, 0.0, 1.0, a, b), label=lbl, color=col, linestyle=ls, lw=2.0
        )
    ax.semilogy(
        x_tail,
        norm.pdf(x_tail, loc=0.0, scale=1.0),
        label=r"Standard Normal $\mathcal{N}(0, 1)$",
        color="#444444",
        linestyle="--",
        lw=1.5,
    )
    ax.set_ylim(1e-7, 1.3)
    ax.set_title("(b) Log-Density Decay: Polynomial vs. Gaussian Tails", loc="left")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x) [log scale]")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="lower center")

    # --- Panel C: Hazard Rate Function h(x) = f(x) / S(x) ---
    ax = axes[1, 0]
    x_haz = np.linspace(-5.0, 8.0, 700)
    for a, b, lbl, col, ls in configs_a:
        ax.plot(
            x_haz,
            hazard(x_haz, 0.0, 1.0, a, b),
            label=lbl,
            color=col,
            linestyle=ls,
            lw=2.0,
        )
    ax.set_title("(c) Hazard Rate Function h(x) = f(x) / S(x)", loc="left")
    ax.set_xlabel("x")
    ax.set_ylabel("Hazard Rate h(x)")
    ax.set_ylim(0.0, 2.65)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper right", fontsize=7.9)

    # --- Panel D: Parameter Cone & Moment Existence Regimes ---
    ax = axes[1, 1]
    alpha_grid = np.linspace(0.5, 5.0, 300)
    ax.fill_between(
        alpha_grid,
        -alpha_grid / 2.0,
        alpha_grid / 2.0,
        color="#E6F2FA",
        label=r"Valid Parameter Cone ($|\beta| < \alpha/2$)",
    )
    a_mean = np.linspace(1.0, 5.0, 200)
    ax.fill_between(
        a_mean,
        -(a_mean - 1.0) / 2.0,
        (a_mean - 1.0) / 2.0,
        color="#B3D9F2",
        label=r"Finite Mean Region ($\min(\gamma_L, \gamma_R) > 1$)",
    )
    a_var = np.linspace(2.0, 5.0, 200)
    ax.fill_between(
        a_var,
        -(a_var - 2.0) / 2.0,
        (a_var - 2.0) / 2.0,
        color="#66B2E6",
        label=r"Finite Variance Region ($\min(\gamma_L, \gamma_R) > 2$)",
    )
    ax.plot(alpha_grid, alpha_grid / 2.0, color="#004C80", lw=1.5)
    ax.plot(alpha_grid, -alpha_grid / 2.0, color="#004C80", lw=1.5)
    ax.axhline(0.0, color="#555555", lw=0.9, linestyle=":")
    # Mark exact Student-t_2 special case at (alpha=2, beta=0)
    ax.scatter([2.0], [0.0], color="#D55E00", s=42, zorder=6, label=r"Student-$t_2$ ($\alpha=2, \beta=0$)")
    ax.set_title("(d) Parameter Cone & Moment Existence Regimes", loc="left")
    ax.set_xlabel(r"Tail Concentration ($\alpha$)")
    ax.set_ylabel(r"Skew-Tilt Parameter ($\beta$)")
    ax.set_xlim(0.5, 5.0)
    ax.set_ylim(-2.6, 3.25)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper left", fontsize=7.9)

    fig.suptitle(
        "Theoretical Properties of the Asymmetric Log-Hyperbolic Logistic (ALHL) Distribution",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved high-resolution figure: {output_path}")


if __name__ == "__main__":
    generate_figure1()
