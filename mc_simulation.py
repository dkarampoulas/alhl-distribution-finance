"""Monte Carlo simulation study of MLE consistency, RMSE, and 95% CI coverage for ALHL."""

import numpy as np
import pandas as pd

from alhl import fit_mle, rvs


def run_monte_carlo(
    true_params: tuple[float, float, float, float] = (0.0, 1.0, 2.5, 0.4),
    sample_sizes: tuple[int, ...] = (250, 1000, 2500),
    reps: int = 500,
    seed: int = 2026,
) -> pd.DataFrame:
    true_arr = np.asarray(true_params, dtype=float)
    param_names = ["mu", "sigma", "alpha", "beta"]
    rng = np.random.default_rng(seed)
    all_rows = []

    for n in sample_sizes:
        estimates = np.zeros((reps, 4), dtype=float)
        ses = np.zeros((reps, 4), dtype=float)

        for r in range(reps):
            sample = rvs(n, *true_arr, rng=rng)
            fit = fit_mle(sample, compute_se=True)
            estimates[r] = fit["params"]
            ses[r] = fit["se"]

        mean_est = np.mean(estimates, axis=0)
        bias = mean_est - true_arr
        emp_sd = np.std(estimates, axis=0, ddof=1)
        rmse = np.sqrt(np.mean((estimates - true_arr) ** 2, axis=0))
        mean_se = np.nanmean(ses, axis=0)

        # Empirical 95% Wald confidence interval coverage
        valid = np.isfinite(ses) & (ses > 0.0)
        covered = (np.abs(estimates - true_arr) <= 1.959964 * ses) & valid
        cov95 = np.sum(covered, axis=0) / np.maximum(np.sum(valid, axis=0), 1) * 100.0

        df_n = pd.DataFrame({
            "n": n,
            "Param": param_names,
            "True": true_arr,
            "Mean_Est": np.round(mean_est, 4),
            "Bias": np.round(bias, 4),
            "RMSE": np.round(rmse, 4),
            "Emp_SD": np.round(emp_sd, 4),
            "Mean_SE": np.round(mean_se, 4),
            "Cov95_%": np.round(cov95, 1),
        })
        print(f"\n=== Monte Carlo Simulation (n={n}, replications={reps}) ===")
        print(df_n.drop(columns=["n"]).to_string(index=False))
        all_rows.append(df_n)

    return pd.concat(all_rows, ignore_index=True)


if __name__ == "__main__":
    run_monte_carlo()
