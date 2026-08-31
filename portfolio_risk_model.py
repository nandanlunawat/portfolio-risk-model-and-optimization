"""Mean-variance portfolio model for 10 NSE stocks.

Estimates mean returns and a covariance matrix from daily log returns,
derives minimum-variance and maximum-Sharpe portfolios (with and without a
no-short constraint) and reports Sharpe ratio, historical VaR and ES.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# --- constants and paths ---------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TICKERS = ["REL", "INFY", "PWG", "BPCL", "GRASIM", "LT",
           "SUNPHAR", "AIRTEL", "SBI", "TSTEEL"]

# Modelling assumption: a flat 7% p.a. risk-free rate over the sample period,
# converted to a daily rate over 252 trading days.
RISK_FREE_ANNUAL = 0.07
TRADING_DAYS_PER_YEAR = 252
RISK_FREE_DAILY = RISK_FREE_ANNUAL / TRADING_DAYS_PER_YEAR

CONFIDENCE = 0.95   # VaR / ES confidence level


# --- data ------------------------------------------------------------------
def load_returns():
    """Daily log returns from adjusted close prices."""
    prices = pd.read_csv(DATA_DIR / "prices_10stocks_2yr.csv",
                         index_col=0, parse_dates=True)[TICKERS]
    if prices.isna().any().any():
        raise ValueError("missing values in price data")
    return np.log(prices / prices.shift(1)).dropna()


def check_covariance(covariance):
    """A usable covariance matrix must be symmetric and positive definite."""
    if not np.allclose(covariance, covariance.T):
        raise ValueError("covariance matrix is not symmetric")
    min_eigenvalue = np.linalg.eigvalsh(covariance).min()
    if min_eigenvalue <= 0:
        raise ValueError(f"covariance not positive definite "
                         f"(min eigenvalue {min_eigenvalue:.2e})")
    return min_eigenvalue


# --- optimisation ----------------------------------------------------------
def minimum_variance_weights(covariance):
    # closed form: w = Sigma^-1 1 / (1' Sigma^-1 1)
    ones = np.ones(len(covariance))
    raw = np.linalg.solve(covariance, ones)
    return raw / raw.sum()


def tangency_weights(mean_returns, covariance, risk_free=RISK_FREE_DAILY):
    # closed form: w proportional to Sigma^-1 (mu - rf), scaled to sum to 1
    raw = np.linalg.solve(covariance, mean_returns - risk_free)
    return raw / raw.sum()


def minimum_variance_no_short(mean_returns, covariance, target_return=None):
    """Minimise w'Sigma w with sum(w)=1 and 0 <= w <= 1 (SLSQP)."""
    n = len(mean_returns)
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if target_return is not None:
        constraints.append(
            {"type": "eq", "fun": lambda w: w @ mean_returns - target_return})
    result = minimize(lambda w: w @ covariance @ w, np.full(n, 1 / n),
                      jac=lambda w: 2 * covariance @ w,
                      method="SLSQP", bounds=[(0.0, 1.0)] * n,
                      constraints=constraints,
                      options={"maxiter": 1000, "ftol": 1e-14})
    if not result.success:
        raise RuntimeError(f"no-short optimisation failed: {result.message}")
    return result.x


def maximum_sharpe_no_short(mean_returns, covariance,
                            risk_free=RISK_FREE_DAILY):
    """Maximise (w'mu - rf) / sqrt(w'Sigma w) with sum(w)=1, 0 <= w <= 1."""
    n = len(mean_returns)

    def negative_sharpe(w):
        return -(w @ mean_returns - risk_free) / np.sqrt(w @ covariance @ w)

    result = minimize(negative_sharpe, np.full(n, 1 / n),
                      method="SLSQP", bounds=[(0.0, 1.0)] * n,
                      constraints=[{"type": "eq",
                                    "fun": lambda w: w.sum() - 1}],
                      options={"maxiter": 1000, "ftol": 1e-14})
    if not result.success:
        raise RuntimeError(f"max-Sharpe optimisation failed: {result.message}")
    return result.x


def build_portfolios(mean_returns, covariance):
    return {
        "GMV": minimum_variance_weights(covariance),
        "Tangency": tangency_weights(mean_returns, covariance),
        "GMV no-short": minimum_variance_no_short(mean_returns, covariance),
        "Tangency no-short": maximum_sharpe_no_short(mean_returns, covariance),
    }


NO_SHORT = {"GMV no-short", "Tangency no-short"}


def check_weights(portfolios):
    """Budget constraint for all portfolios, bounds for the constrained ones."""
    for name, weights in portfolios.items():
        if abs(weights.sum() - 1) > 1e-8:
            raise AssertionError(f"{name}: weights sum to {weights.sum()}")
        if name in NO_SHORT and (weights.min() < -1e-8
                                 or weights.max() > 1 + 1e-8):
            raise AssertionError(f"{name}: no-short bounds violated")


# --- risk metrics ----------------------------------------------------------
def historical_var_es(portfolio_returns, confidence=CONFIDENCE):
    """1-day historical VaR and ES as positive losses (empirical quantile)."""
    tail_quantile = np.quantile(portfolio_returns, 1 - confidence)
    var = -tail_quantile
    es = -portfolio_returns[portfolio_returns <= tail_quantile].mean()
    return var, es


def portfolio_metrics(weights, returns, mean_returns, covariance):
    expected_return = weights @ mean_returns
    volatility = np.sqrt(weights @ covariance @ weights)
    sharpe_daily = (expected_return - RISK_FREE_DAILY) / volatility
    var95, es95 = historical_var_es(returns.values @ weights)
    return {"E[Rp]_daily": expected_return,
            "Vol_daily": volatility,
            "Sharpe_daily": sharpe_daily,
            "Sharpe_annualised": sharpe_daily * np.sqrt(TRADING_DAYS_PER_YEAR),
            "HistVaR95_1d": var95,
            "HistES95_1d": es95}


# --- efficient frontier ----------------------------------------------------
def unconstrained_frontier(mean_returns, covariance, gmv):
    # two-fund theorem: combinations of two frontier portfolios span it
    second = np.linalg.solve(covariance, mean_returns)
    second = second / second.sum()
    points = []
    for a in np.linspace(-1.5, 2.5, 200):
        w = a * gmv + (1 - a) * second
        points.append((np.sqrt(w @ covariance @ w), w @ mean_returns))
    return np.array(points)


def no_short_frontier(mean_returns, covariance, n_points=60):
    # target returns strictly inside the feasible range [min mu, max mu]
    targets = np.linspace(mean_returns.min(), mean_returns.max(),
                          n_points + 2)[1:-1]
    points = []
    for target in targets:
        w = minimum_variance_no_short(mean_returns, covariance, target)
        points.append((np.sqrt(w @ covariance @ w), w @ mean_returns))
    return np.array(points)


def plot_frontier(mean_returns, covariance, portfolios, n_observations):
    frontier_u = unconstrained_frontier(mean_returns, covariance,
                                        portfolios["GMV"])
    frontier_c = no_short_frontier(mean_returns, covariance)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(frontier_u[:, 0], frontier_u[:, 1], lw=1.5, color="#4878CF",
            label="Unconstrained frontier (shorts allowed)")
    ax.plot(frontier_c[:, 0], frontier_c[:, 1], lw=1.5, color="#6ACC65",
            label="No-short frontier (0 ≤ w ≤ 1)")

    asset_vols = np.sqrt(np.diag(covariance))
    ax.scatter(asset_vols, mean_returns, s=25, color="grey", zorder=3)
    for name, x, y in zip(TICKERS, asset_vols, mean_returns):
        ax.annotate(name, (x, y), fontsize=7, xytext=(4, 2),
                    textcoords="offset points")

    for name, marker, colour in [("GMV", "D", "#D65F5F"),
                                 ("Tangency", "*", "#B47CC7")]:
        w = portfolios[name]
        ax.scatter(np.sqrt(w @ covariance @ w), w @ mean_returns,
                   marker=marker, s=160, color=colour, zorder=4,
                   label=f"{name} (unconstrained)")

    w_tan = portfolios["Tangency"]
    tan_vol = np.sqrt(w_tan @ covariance @ w_tan)
    tan_ret = w_tan @ mean_returns
    xs = np.linspace(0, frontier_u[:, 0].max(), 50)
    ax.plot(xs, RISK_FREE_DAILY + xs * (tan_ret - RISK_FREE_DAILY) / tan_vol,
            "--", lw=1, color="#B47CC7", label="Capital allocation line")

    ax.set_xlabel("Volatility (daily)")
    ax.set_ylabel("Expected return (daily)")
    ax.set_title(f"Efficient frontier, 10-stock NSE universe "
                 f"({n_observations} daily log returns, Mar 2022 - Feb 2024)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "efficient_frontier.png", dpi=150)
    plt.close(fig)


# --- main ------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    returns = load_returns()
    mean_returns = returns.mean().values
    covariance = np.cov(returns.values, rowvar=False, ddof=0)

    min_eigenvalue = check_covariance(covariance)
    portfolios = build_portfolios(mean_returns, covariance)
    check_weights(portfolios)

    print(f"{len(returns)} daily log returns, {len(TICKERS)} stocks")
    print(f"risk-free assumption: {RISK_FREE_ANNUAL:.0%} p.a. "
          f"= {RISK_FREE_DAILY:.6%}/day")
    print(f"covariance: symmetric, positive definite "
          f"(min eigenvalue {min_eigenvalue:.2e})")
    print("constraints: budget and no-short bounds satisfied\n")

    rows = []
    for name, weights in portfolios.items():
        row = {"Portfolio": name,
               "Constraint": ("0<=w<=1" if name in NO_SHORT
                              else "shorts allowed")}
        row.update({t: round(weights[i], 6) for i, t in enumerate(TICKERS)})
        row.update({k: round(v, 6) for k, v in
                    portfolio_metrics(weights, returns, mean_returns,
                                      covariance).items()})
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("Portfolio")
    summary.to_csv(OUTPUT_DIR / "results_summary.csv")

    print("Weights (%):")
    print((summary[TICKERS].T * 100).round(2).to_string())
    print("\nRisk/return metrics:")
    print(summary.drop(columns=TICKERS).to_string())

    plot_frontier(mean_returns, covariance, portfolios, len(returns))
    print("\nWrote results_summary.csv and efficient_frontier.png to outputs/")


if __name__ == "__main__":
    main()
