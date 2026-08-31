# Portfolio Risk Model — 10 NSE Stocks

Mean–variance portfolio optimisation with historical risk measures, extended with a linear factor model that decomposes portfolio risk into market, sector and stock-specific components.

## Objective

Two questions a risk analyst would ask of a small equity portfolio: which combinations of these stocks are efficient in risk/return terms, and once a portfolio is chosen, what drives its risk — broad market moves, sector effects, or individual names?

## Data and sources

Ten NSE large-caps: Reliance, Infosys, Power Grid, BPCL, Grasim, L&T, Sun Pharma, Bharti Airtel, SBI, Tata Steel. Daily split/bonus-adjusted closes, March 2022 – February 2024 (494 daily log returns). Factor data: the NIFTY 50 index and fifteen sector peer stocks used to build IT, banking and pharma factors. All series were fetched from Yahoo Finance with `yfinance` (tickers such as RELIANCE.NS, ^NSEI) and are committed in `data/`, so results reproduce offline. During development the stock prices were reconciled date-by-date against the original Excel version of this project; the differences all traced to corporate-action adjustments (1:1 bonus issues for Reliance and BPCL, a rights issue for Grasim), which affect price levels but not returns.

## Methodology

**Baseline** (`src/portfolio_risk_model.py`). Log returns; mean vector and population covariance (ddof=0) from the same 494 observations. Four portfolios: global minimum-variance and tangency (maximum Sharpe) in closed form, and no-short versions (0 ≤ w ≤ 1) via SLSQP. Metrics per portfolio: expected return, volatility, daily and annualised Sharpe, and 1-day historical VaR and Expected Shortfall at 95% from the portfolio's realised return series (positive-loss convention). The efficient frontier is traced by the two-fund theorem (unconstrained) and by minimum-variance optimisation over target returns (no-short).

**Factor model** (`src/factor_risk_model.py`). Per stock, R = α + Bf + ε estimated by OLS; implied covariance Σ = BFB′ + D with F the factor covariance and D the diagonal of residual variances. Factors: NIFTY 50 plus three sector basket factors, each an equal-weighted basket of five large-cap peers residualised against the market. The factor covariance is used for risk decomposition and out-of-sample comparison only; portfolio weights always come from the empirical covariance.

Two design choices: the sector baskets exclude the portfolio's own stocks (IT excludes INFY, Bank excludes SBI, Pharma excludes SUNPHAR), because the official sector indices contain those stocks and would partly explain each stock with itself; and residualisation makes each sector factor uncorrelated with the market, so the market's risk share is well defined — sector factors remain correlated with each other, so per-factor contributions use the Euler allocation, which sums to systematic variance but splits cross-factor covariance by convention.

**Out-of-sample validation.** Both covariance estimators are fitted on a training window and their forecasts compared with the realised covariance of the subsequent holdout window, on two error metrics (mean absolute element error and relative Frobenius norm), across two chronological splits (75/25 and 50/50). Portfolios are formed on training data only.

## Assumptions

Risk-free rate: a flat 7% p.a., converted to daily as 0.07/252 — a modelling assumption for the period, not an observed market series. Annualisation of Sharpe by √252 assumes i.i.d. daily returns. Fixed weights with no rebalancing, transaction costs or dividends. Factor loadings constant over the sample. Residuals uncorrelated across stocks (diagonal D).

## Project structure

```
portfolio-risk-model/
├── README.md
├── requirements.txt
├── portfolio_risk_analysis.ipynb    annotated walkthrough with charts
├── data/
│   ├── prices_10stocks_2yr.csv      10 stocks, daily adjusted closes
│   ├── factor_indices_2yr.csv       NIFTY 50 / IT / Bank / Pharma levels
│   └── sector_peers_2yr.csv         15 peer stocks for the sector baskets
├── src/
│   ├── portfolio_risk_model.py      baseline mean-variance model
│   └── factor_risk_model.py         factor model, decomposition, validation
└── outputs/                         generated tables and charts
```

## Key findings

Full results are generated into `outputs/` by the two scripts; headline numbers from the current data:

The unconstrained GMV portfolio has daily volatility 0.0077 with 1-day VaR95 of 1.1%; the tangency portfolio earns a higher in-sample mean (annualised Sharpe 2.3 in this bullish sample) at volatility 0.0114 and VaR95 of 1.7%. The no-short tangency portfolio reaches Sharpe 1.9 at volatility 0.0082.

The factor decomposition is the central result: under this factor specification, minimum-variance portfolios are about two-thirds systematic risk, almost all of it market; the concentrated tangency portfolio is 78% idiosyncratic. That difference quantifies why the tangency portfolio's in-sample Sharpe should not be extrapolated — most of its risk is single-name, not compensated market exposure. These percentages are model-dependent estimates, not causal facts.

Out of sample, the factor covariance does not beat the plain empirical covariance on either error metric, consistently across both chronological splits (75/25: mean absolute error 3.7e-05 vs 3.4e-05, relative Frobenius error 0.53 vs 0.49; the 50/50 split gives the same ordering). Both estimators over-predicted holdout volatility because the later sample was calmer. This is expected: factor structure pays off in large universes where the sample covariance is noisy or singular; with 10 assets and 494 observations the sample covariance is already well estimated, so the factor model's value here is the decomposition, not covariance estimation. Sharpe ratios are unstable in both directions across every split (minimum-variance portfolios earned far more per unit of risk in the rally-dominated holdouts, tangency portfolios less), so no Sharpe from this window should be read as an expectation; the 50/50 split also shows that a tangency portfolio estimated from one year of data takes extreme positions.

Diagnostics reported on each run: factor VIFs at most 1.27; residual cross-correlations mean |ρ| 0.07 with a maximum of 0.23 (BPCL–SBI), so the diagonal-D assumption is approximate; implied and empirical covariances correlate 0.80 off-diagonal; both covariance matrices are symmetric positive definite; all weight vectors satisfy their budget and bound constraints.

## Limitations

Mean returns are the weakest input: most are statistically indistinguishable from zero at this sample size, so tangency weights are sensitive to estimation noise, which mean-variance optimisation amplifies. The two-year window spans different market regimes with loadings and covariances held constant (half-sample covariance estimates correlate only 0.63 off-diagonal). The 95% tail rests on roughly 25 observations; 99% risk measures would not be supported. Sector baskets are equal-weighted proxies rather than investable indices, and each sector factor is relevant to only one or two portfolio stocks; there is no dedicated energy or commodity factor, which is why REL, BPCL and PWG fit least well. The market factor contains the portfolio stocks at their (small) index weights, standard practice for market betas. The universe was fixed at the end of the period, so results carry a degree of survivorship. Returns exclude dividends and trading costs. High annualised Sharpe ratios reflect a strongly bullish Indian equity period, not a repeatable expectation.

## Reproduction

```
pip install -r requirements.txt
python src/portfolio_risk_model.py
python src/factor_risk_model.py
```

Both scripts use paths relative to the project root, create `outputs/` if needed, and print their diagnostics. The notebook (`jupyter notebook portfolio_risk_analysis.ipynb`) reruns the same functions interactively.
