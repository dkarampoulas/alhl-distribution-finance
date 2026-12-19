# Asymmetric Log-Hyperbolic Logistic (ALHL) Distribution

An undergraduate mathematical statistics research paper and Python implementation introducing the **Asymmetric Log-Hyperbolic Logistic (ALHL)** distribution for modeling skewed, heavy-tailed financial returns and coherent tail-risk metrics.

## Key Theoretical & Empirical Highlights
- **Necessary & Sufficient $C^\infty$ Formulation:** Elementary closed-form CDF and PDF built on the logistic link with kernel $g(z) = \alpha \operatorname{arcsinh}(z) + \beta \ln(1 + z^2)$, valid if and only if $|\beta| < \alpha/2$.
- **Unification of Classical Families:**
  1. Reduces at $\beta = 0$ to the symmetric **Tadikamalla–Johnson $L_U$** distribution ($X = \mu + \sigma \sinh(L/\alpha)$).
  2. Reduces at $(\alpha, \beta) = (2, 0)$ (with $\sigma = \sqrt{2}\,s$) to the **exact Student-$t$ distribution with $\nu = 2$ degrees of freedom**.
  3. Admits an **Asymmetric Odd Log-Logistic Student-$t_2$** representation $F(x) = u(z)^{\gamma_L/2} / [u(z)^{\gamma_L/2} + 4^\beta (1 - u(z))^{\gamma_R/2}]$, providing a closed-form elementary counterpart to the incomplete-beta **Jones–Faddy Skew-$t$** family.
- **Strict Unimodality, Euler Variance & Quantile Moments:** Analytically strictly unimodal across the entire parameter cone with invariant median $\operatorname{Med}(X) = \mu$, distinct tail indices $\gamma_L = \alpha - 2\beta$ and $\gamma_R = \alpha + 2\beta$, moment condition $\mathbb{E}[|X|^r] < \infty \iff \alpha - 2|\beta| > r$, closed-form symmetric variance $\operatorname{Var}(X) = \frac{\sigma^2}{2}\bigl(\frac{2\pi/\alpha}{\sin(2\pi/\alpha)} - 1\bigr)$ ($\alpha > 2$) via Euler's reflection formula, and finite Bowley–Galton skewness ($S_B$) & Moors octile kurtosis ($K_M$) across all heavy-tailed regimes.
- **Hyperbolic Newton–Raphson & Unconstrained Fisher MLE:** Globally convergent quantile solver in $u = \operatorname{arcsinh}(z)$ coordinates (`1e-13` precision) and smooth unconstrained MLE via $\phi = (\mu, \ln\sigma, \ln\gamma_L, \ln\gamma_R) \in \mathbb{R}^4$ with analytical gradients, observed Fisher standard errors, and 500-replication Monte Carlo validation ($n \in \{250, 1{,}000, 2{,}500\}$).
- **Financial Risk Benchmarks:** Evaluated against Normal, Student-$t$, Symmetric $L_U$, Johnson $S_U$, and Jones–Faddy Skew-$t$ on daily NASDAQ Composite log-returns (`^IXIC`, $n = 5{,}515$, LRT for $\beta=0$: $p = 2.07 \times 10^{-7}$) and out-of-sample $99\%$ Value-at-Risk & Expected Shortfall backtesting on Gold futures (`GC=F`, $n_{\text{test}} = 953$, Kupiec POF test $p = 0.1737$, predicted $\text{ES}_{0.99} = -5.18\%$ vs. empirical $-5.15\%$).

## Repository Structure
- `distribution_alhl.pdf` — Compiled 11-page mathematical statistics research paper.
- `Distribution.tex` — Complete Overleaf-ready LaTeX source with full proofs, tables, figures, and bibliography.
- `alhl.py` — Core mathematical module (CDF, PDF, survival, hazard, hyperbolic Newton–Raphson `ppf`, `rvs`, analytical-gradient unconstrained MLE, Fisher standard errors, and nested LRT).
- `test_alhl.py` — Mathematical verification test suite (normalization, Student-$t_2$ reduction, reflection duality, quantile inversion precision, and MLE recovery).
- `figure1_theoretical.py` — Generates the 4-panel theoretical figure (`figure1_alhl_properties.png`).
- `mc_simulation.py` — 500-replication Monte Carlo study for bias, RMSE, Fisher SE accuracy, and 95% confidence interval coverage.
- `nasdaq_compare.py` — Six-model MLE goodness-of-fit benchmark on NASDAQ log-returns and 2-panel diagnostic plot (`figure2_empirical_fit.png`).
- `var_backtest.py` — Out-of-sample $99\%$ VaR and Expected Shortfall backtesting on Gold futures with Kupiec's POF test.
- `requirements.txt` — Python package dependencies for reproducible execution.

## Quick Start
```bash
pip install -r requirements.txt
python test_alhl.py
python figure1_theoretical.py
python nasdaq_compare.py
python var_backtest.py
python mc_simulation.py
```

To compile the paper on **Overleaf**, upload `Distribution.tex`, `figure1_alhl_properties.png`, and `figure2_empirical_fit.png` to the same project folder and compile with `pdfLaTeX`.
