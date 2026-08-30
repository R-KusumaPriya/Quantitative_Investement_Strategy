import numpy as np
import pandas as pd


def annualized_statistics(prices, periods_per_year=252):
    returns = prices.pct_change().dropna()
    expected_returns = returns.mean() * periods_per_year
    covariance = returns.cov() * periods_per_year
    correlation = returns.corr()
    return returns, expected_returns, covariance, correlation


def random_portfolios(expected_returns, covariance, n=10000, risk_free_rate=0.04, seed=42):
    rng = np.random.default_rng(seed)
    assets = list(expected_returns.index)
    weights = rng.dirichlet(np.ones(len(assets)), size=n)
    mu, sigma = expected_returns.to_numpy(), covariance.to_numpy()
    returns = weights @ mu
    risks = np.sqrt(np.einsum("ij,jk,ik->i", weights, sigma, weights))
    sharpes = (returns - risk_free_rate) / np.where(risks == 0, np.nan, risks)
    result = pd.DataFrame({f"weight_{asset}": weights[:, i] for i, asset in enumerate(assets)})
    result["return"], result["risk"], result["sharpe"] = returns, risks, sharpes
    return result


def select_optimal_portfolios(simulations):
    return simulations.loc[simulations["risk"].idxmin()], simulations.loc[simulations["sharpe"].idxmax()]
