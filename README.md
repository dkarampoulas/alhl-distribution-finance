# Asymmetric Log-Hyperbolic Logistic (ALHL) Distribution

An undergraduate research paper and Python implementation introducing the **Asymmetric Log-Hyperbolic Logistic (ALHL)** distribution for modeling skewed, heavy-tailed financial returns and quantitative risk metrics.

## Overview
- **Smooth $C^\infty$ Formulation:** Closed-form CDF and PDF built on a logistic transformation with kernel $g(z) = \alpha \operatorname{arcsinh}(z) + \beta \ln(1 + z^2)$ for $|\beta| < \alpha/2$.
- **Asymmetric Tail Control:** Distinct polynomial tail indices $\gamma_L = \alpha - 2\beta$ and $\gamma_R = \alpha + 2\beta$ with explicit moment existence conditions.
- **MLE & Monte Carlo Validation:** Bounded quasi-Newton estimation (`L-BFGS-B`) tested across sample sizes $n = 250$ and $n = 1{,}000$ ($200$ replications).
- **Financial Benchmarks:** Evaluated on daily NASDAQ Composite log-returns (`^IXIC`, AIC/BIC comparison) and out-of-sample $99\%$ Value-at-Risk ($\text{VaR}_{0.99}$) backtesting on Gold futures (`GC=F`).

## Repository Structure
- `figure1_theoretical.py` — Generates multi-panel theoretical plots (`figure1_alhl_properties.png`).
- `nasdaq_compare.py` — MLE parameter estimation and AIC/BIC benchmark comparison on NASDAQ log-returns.
- `var_backtest.py` — Out-of-sample $99\%$ VaR backtesting on Gold futures.
- `mc_simulation.py` — Monte Carlo simulation study for bias and RMSE analysis.
- `Distribution.pdf` — Compiled research paper (LaTeX / Overleaf).

## Quick Start
```bash
pip install numpy scipy matplotlib pandas yfinance
python figure1_theoretical.py
python nasdaq_compare.py
python var_backtest.py
python mc_simulation.py