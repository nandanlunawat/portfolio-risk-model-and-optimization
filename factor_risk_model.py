"""Factor risk model: R = alpha + Bf + eps, Sigma_factor = B F B' + D.

Decomposes the risk of the baseline portfolios into market, sector and
stock-specific components, and validates both covariance estimators out of
sample. Sector factors are leave-one-out peer baskets (excluding INFY, SBI
and SUNPHAR from their own sectors) residualised against the market, so each
sector factor is uncorrelated with the market but not with the other sectors;
per-factor risk contributions therefore use the Euler allocation, which sums
to systematic variance but splits cross-factor covariance by convention.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from portfolio_risk_model import (TICKERS, load_returns, check_covariance,
                                  build_portfolios, check_weights)

# --- constants and paths ---------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

FACTOR_NAMES = ["MKT", "IT", "BANK", "PHARMA"]
SECTOR_BASKETS = {   # equal-weighted peers; each excludes the portfolio stock
    "IT":     ["TCS.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS", "LTTS.NS"],
    "BANK":   ["HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS",
               "AXISBANK.NS", "INDUSINDBK.NS"],
    "PHARMA": ["DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS", "LUPIN.NS",
               "AUROPHARMA.NS"],
}
HOLDOUT_FRACTION = 0.25   # last quarter of the sample kept for validation


# --- factor construction ---------------------------------------------------
def load_aligned_data():
    """Stock, index and peer returns restricted to their common dates."""
    stock_returns = load_returns()
    index_prices = pd.read_csv(DATA_DIR / "factor_indices_2yr.csv",
                               index_col=0, parse_dates=True)
    peer_prices = pd.read_csv(DATA_DIR / "sector_peers_2yr.csv",
                              index_col=0, parse_dates=True)
    if index_prices.isna().any().any() or peer_prices.isna().any().any():
        raise ValueError("missing values in factor data")
    index_returns = np.log(index_prices / index_prices.shift(1)).dropna()
    peer_returns = np.log(peer_prices / peer_prices.shift(1)).dropna()

    common = stock_returns.index.intersection(index_returns.index) \
                                .intersection(peer_returns.index)
    return (stock_returns.loc[common], index_returns.loc[common],
            peer_returns.loc[common])


def residualise(series, market):
    # keep the part of the series the market does not explain
    slope, intercept = np.polyfit(market, series, 1)
    return series - (intercept + slope * market)


def build_factors(index_returns, peer_returns):
    market = index_returns["NIFTY50"]
    factors = pd.DataFrame({"MKT": market})
    for name, members in SECTOR_BASKETS.items():
        basket = peer_returns[members].mean(axis=1)
        factors[name] = residualise(basket, market)
    return factors


# --- factor estimation -----------------------------------------------------
def estimate_factor_model(stock_returns, factors):
    """One OLS regression per stock; returns loadings and Sigma components."""
    design = np.column_stack([np.ones(len(factors)), factors.values])
    coefficients, _, _, _ = np.linalg.lstsq(design, stock_returns.values,
                                            rcond=None)
    alphas = coefficients[0]
    loadings = coefficients[1:].T                      # stocks x factors
    residuals = stock_returns.values - design @ coefficients
    r_squared = 1 - residuals.var(axis=0) / stock_returns.values.var(axis=0)
    factor_covariance = np.cov(factors.values, rowvar=False, ddof=0)
    residual_variance = np.diag(residuals.var(axis=0, ddof=0))
    return alphas, loadings, residuals, r_squared, factor_covariance, \
        residual_variance


def implied_covariance(loadings, factor_covariance, residual_variance):
    return loadings @ factor_covariance @ loadings.T + residual_variance


# --- risk decomposition ----------------------------------------------------
def decompose_portfolio(weights, loadings, factor_covariance,
                        residual_variance):
    """Systematic vs idiosyncratic variance and Euler factor contributions."""
    systematic = weights @ loadings @ factor_covariance @ loadings.T @ weights
    idiosyncratic = weights @ residual_variance @ weights
    exposures = loadings.T @ weights                   # x = B'w
    contributions = exposures * (factor_covariance @ exposures)
    return systematic, idiosyncratic, contributions


# --- diagnostics -----------------------------------------------------------
def run_diagnostics(factors, residuals, sigma_factor, sigma_empirical):
    off_diag = ~np.eye(len(TICKERS), dtype=bool)
    print("Diagnostics")

    corr = factors.corr().values
    vif = np.diag(np.linalg.inv(np.corrcoef(factors.values, rowvar=False)))
    print(f"  factor correlations: sector vs MKT = 0 by construction; "
          f"IT/BANK {corr[1, 2]:+.2f}, IT/PHARMA {corr[1, 3]:+.2f}, "
          f"BANK/PHARMA {corr[2, 3]:+.2f}")
    print("  VIF: " + ", ".join(f"{n} {v:.2f}"
                                for n, v in zip(FACTOR_NAMES, vif)))

    residual_corr = np.corrcoef(residuals, rowvar=False)
    i, j = np.unravel_index(
        np.abs(np.where(off_diag, residual_corr, 0)).argmax(),
        residual_corr.shape)
    print(f"  residual cross-correlation: mean |rho| "
          f"{np.abs(residual_corr[off_diag]).mean():.3f}, max "
          f"{np.abs(residual_corr[off_diag]).max():.3f} "
          f"({TICKERS[i]}-{TICKERS[j]}); diagonal-D is an approximation")

    cov_corr = np.corrcoef(sigma_factor[off_diag],
                           sigma_empirical[off_diag])[0, 1]
    print(f"  implied vs empirical covariance: off-diagonal correlation "
          f"{cov_corr:.3f}; diagonals match by the OLS identity")


# --- out-of-sample covariance validation -----------------------------------
def out_of_sample_validation(stock_returns, index_returns, peer_returns,
                             holdout_fraction=HOLDOUT_FRACTION):
    """Estimate both covariance matrices on a training window and compare
    them with the realised covariance of a chronological holdout window."""
    split = int(len(stock_returns) * (1 - holdout_fraction))
    train, test = stock_returns.iloc[:split], stock_returns.iloc[split:]

    sigma_emp_train = np.cov(train.values, rowvar=False, ddof=0)
    # factor data selected by the training dates, not by position
    factors_train = build_factors(index_returns.loc[train.index],
                                  peer_returns.loc[train.index])
    _, loadings, _, _, f_cov, d_var = estimate_factor_model(train,
                                                            factors_train)
    sigma_fac_train = implied_covariance(loadings, f_cov, d_var)
    sigma_realised = np.cov(test.values, rowvar=False, ddof=0)

    def mean_abs_error(predicted):
        upper = np.triu_indices(len(TICKERS))   # unique elements only
        return np.abs(predicted[upper] - sigma_realised[upper]).mean()

    def relative_frobenius_error(predicted):
        return (np.linalg.norm(predicted - sigma_realised, "fro")
                / np.linalg.norm(sigma_realised, "fro"))

    print(f"\nOut-of-sample covariance validation "
          f"(train {len(train)} obs {train.index[0].date()}"
          f"..{train.index[-1].date()}, "
          f"holdout {len(test)} obs {test.index[0].date()}"
          f"..{test.index[-1].date()})")
    print(f"  mean abs covariance error: "
          f"empirical {mean_abs_error(sigma_emp_train):.2e}, "
          f"factor {mean_abs_error(sigma_fac_train):.2e}")
    print(f"  relative Frobenius error:  "
          f"empirical {relative_frobenius_error(sigma_emp_train):.3f}, "
          f"factor {relative_frobenius_error(sigma_fac_train):.3f}")

    # portfolios formed on training data only, to avoid lookahead
    from portfolio_risk_model import RISK_FREE_DAILY, TRADING_DAYS_PER_YEAR
    train_portfolios = build_portfolios(train.mean().values, sigma_emp_train)
    print(f"  {'portfolio':<19}{'pred_emp':>9}{'pred_fac':>9}{'realised':>9}"
          f"{'Sh_train':>9}{'Sh_hold':>9}")
    for name, w in train_portfolios.items():
        pred_emp = np.sqrt(w @ sigma_emp_train @ w)
        pred_fac = np.sqrt(w @ sigma_fac_train @ w)
        realised = np.sqrt(w @ sigma_realised @ w)
        annualise = np.sqrt(TRADING_DAYS_PER_YEAR)
        sharpe_train = ((train.values @ w).mean() - RISK_FREE_DAILY) \
            / pred_emp * annualise
        holdout_series = test.values @ w
        sharpe_holdout = (holdout_series.mean() - RISK_FREE_DAILY) \
            / holdout_series.std(ddof=0) * annualise
        print(f"  {name:<19}{pred_emp:>9.5f}{pred_fac:>9.5f}{realised:>9.5f}"
              f"{sharpe_train:>9.2f}{sharpe_holdout:>9.2f}")


# --- charts ----------------------------------------------------------------
def plot_exposures(loadings):
    fig, ax = plt.subplots(figsize=(9, 5))
    image = ax.imshow(loadings, cmap="RdBu_r", vmin=-1.5, vmax=1.5,
                      aspect="auto")
    ax.set_xticks(range(len(FACTOR_NAMES)), FACTOR_NAMES)
    ax.set_yticks(range(len(TICKERS)), TICKERS)
    for row in range(len(TICKERS)):
        for col in range(len(FACTOR_NAMES)):
            ax.text(col, row, f"{loadings[row, col]:.2f}",
                    ha="center", va="center", fontsize=8)
    ax.set_title("Factor exposures (daily log returns, Mar 2022 - Feb 2024)")
    fig.colorbar(image, label="beta")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "factor_exposures.png", dpi=150)
    plt.close(fig)


def plot_decomposition(results):
    fig, ax = plt.subplots(figsize=(9, 5))
    names = results.index.tolist()
    shares = np.array([[results.loc[n, f"{f}_%ofTotal"]
                        for f in FACTOR_NAMES]
                       + [results.loc[n, "Idiosyncratic_%"]] for n in names])
    bottom = np.zeros(len(names))
    for k, label in enumerate(FACTOR_NAMES + ["Idiosyncratic"]):
        ax.bar(names, shares[:, k], bottom=bottom, label=label)
        bottom += shares[:, k]
    ax.set_ylabel("% of portfolio variance (Euler allocation)")
    ax.set_title("Portfolio variance decomposition")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "risk_decomposition.png", dpi=150)
    plt.close(fig)


# --- main ------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    stock_returns, index_returns, peer_returns = load_aligned_data()
    print(f"{len(stock_returns)} common daily observations across stocks, "
          f"indices and sector peers\n")

    factors = build_factors(index_returns, peer_returns)
    alphas, loadings, residuals, r_squared, factor_covariance, \
        residual_variance = estimate_factor_model(stock_returns, factors)
    sigma_factor = implied_covariance(loadings, factor_covariance,
                                      residual_variance)
    sigma_empirical = np.cov(stock_returns.values, rowvar=False, ddof=0)
    check_covariance(sigma_factor)

    mean_returns = stock_returns.mean().values
    portfolios = build_portfolios(mean_returns, sigma_empirical)
    check_weights(portfolios)

    loadings_table = pd.DataFrame(loadings, index=TICKERS,
                                  columns=FACTOR_NAMES)
    loadings_table["alpha"] = alphas
    loadings_table["R2"] = r_squared
    print("Factor loadings, alpha (daily) and R^2")
    print(loadings_table.round(4).to_string())
    print(f"cross-sectional mean R^2: {r_squared.mean():.3f}\n")

    rows = []
    print("Portfolio risk: empirical vs factor-implied, and decomposition")
    for name, weights in portfolios.items():
        vol_emp = np.sqrt(weights @ sigma_empirical @ weights)
        vol_fac = np.sqrt(weights @ sigma_factor @ weights)
        systematic, idiosyncratic, contributions = decompose_portfolio(
            weights, loadings, factor_covariance, residual_variance)
        total = systematic + idiosyncratic
        rows.append({"Portfolio": name,
                     "Vol_empirical": vol_emp,
                     "Vol_factor_model": vol_fac,
                     "Vol_ratio": vol_fac / vol_emp,
                     "Systematic_%": 100 * systematic / total,
                     "Idiosyncratic_%": 100 * idiosyncratic / total,
                     **{f"{f}_%ofTotal": 100 * c / total
                        for f, c in zip(FACTOR_NAMES, contributions)}})
        print(f"  {name:<18} vol {vol_emp:.5f} empirical / {vol_fac:.5f} "
              f"implied; systematic {100 * systematic / total:.1f}%, "
              f"idiosyncratic {100 * idiosyncratic / total:.1f}%")
    results = pd.DataFrame(rows).set_index("Portfolio")
    pd.concat([loadings_table, results], axis=1).to_csv(
        OUTPUT_DIR / "factor_model_results.csv")

    print()
    run_diagnostics(factors, residuals, sigma_factor, sigma_empirical)
    # two chronological splits, so conclusions do not rest on one holdout
    out_of_sample_validation(stock_returns, index_returns, peer_returns,
                             holdout_fraction=0.25)
    out_of_sample_validation(stock_returns, index_returns, peer_returns,
                             holdout_fraction=0.50)

    plot_exposures(loadings)
    plot_decomposition(results)
    print("\nWrote factor_model_results.csv, factor_exposures.png and "
          "risk_decomposition.png to outputs/")


if __name__ == "__main__":
    main()
