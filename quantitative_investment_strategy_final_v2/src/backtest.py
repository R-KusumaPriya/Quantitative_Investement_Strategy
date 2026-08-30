import numpy as np
import pandas as pd


def max_drawdown(equity):
    return float((equity / equity.cummax() - 1).min())


def annualized_return(equity, periods_per_year=252):
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return 0.0
    years = len(equity) / periods_per_year
    return float(equity.iloc[-1] ** (1 / years) - 1)


def sharpe_ratio(returns, annual_risk_free_rate=0.04, periods_per_year=252):
    daily_rf = (1 + annual_risk_free_rate) ** (1 / periods_per_year) - 1
    excess = returns - daily_rf
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(np.sqrt(periods_per_year) * excess.mean() / std)


def backtest_probability_strategy(prices, buy_probability, threshold=0.70, transaction_cost=0.001, annual_risk_free_rate=0.04):
    prices = prices.loc[buy_probability.index]
    probability = buy_probability.loc[prices.index]
    signal = (probability >= threshold).astype(int)
    next_return = prices.pct_change().shift(-1).fillna(0)
    turnover = signal.diff().abs().fillna(signal)
    strategy_return = signal * next_return - turnover * transaction_cost
    strategy_equity = (1 + strategy_return).cumprod()
    benchmark_return = next_return
    benchmark_equity = (1 + benchmark_return).cumprod()
    result = pd.DataFrame({
        "price": prices, "buy_probability": probability, "buy_signal": signal,
        "next_day_return": next_return, "turnover": turnover,
        "strategy_return": strategy_return, "strategy_equity": strategy_equity,
        "benchmark_return": benchmark_return, "benchmark_equity": benchmark_equity,
    })
    metrics = {
        "threshold": float(threshold),
        "transaction_cost": float(transaction_cost),
        "strategy_total_return": float(strategy_equity.iloc[-1] - 1),
        "strategy_annualized_return": annualized_return(strategy_equity),
        "strategy_sharpe": sharpe_ratio(strategy_return, annual_risk_free_rate),
        "strategy_max_drawdown": max_drawdown(strategy_equity),
        "buy_hold_total_return": float(benchmark_equity.iloc[-1] - 1),
        "buy_hold_annualized_return": annualized_return(benchmark_equity),
        "buy_hold_sharpe": sharpe_ratio(benchmark_return, annual_risk_free_rate),
        "buy_hold_max_drawdown": max_drawdown(benchmark_equity),
        "trades": int(turnover.sum()),
        "days_in_market": int(signal.sum()),
    }
    return result, metrics
