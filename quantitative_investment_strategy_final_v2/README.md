# Quantitative Investment Strategy

End-to-end quantitative finance pipeline combining leakage-safe feature engineering, Random Forest probability-based BUY signals, walk-forward validation, transaction-cost-aware backtesting, benchmarks, and Markowitz portfolio optimization.

## Important: local-data-first

Yahoo Finance can rate-limit automated requests. The main pipeline therefore **does not call Yahoo Finance**. Put the downloaded CSVs in `data/` once, then run the project repeatedly without API calls.

Required files:

- `data/msft_prices.csv` with `Date,Open,High,Low,Close,Volume`
- `data/portfolio_prices.csv` with `Date,MSFT,AAPL,NVDA,AMZN,GOOGL`

Yahoo historical pages:
- https://finance.yahoo.com/quote/MSFT/history/
- https://finance.yahoo.com/quote/AAPL/history/
- https://finance.yahoo.com/quote/NVDA/history/
- https://finance.yahoo.com/quote/AMZN/history/
- https://finance.yahoo.com/quote/GOOGL/history/

## Run

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_pipeline.py
```

If the CSVs are missing, the script stops with a clear message instead of crashing with a Yahoo rate-limit traceback.

## ML pipeline

The model predicts whether the next trading day's adjusted close is higher than today's close.

`P(next-day-up) >= 0.70` -> BUY; otherwise HOLD.

The signal at day `t` earns the return from `t` to `t+1`, preventing same-day target leakage.

Features include 1/5/20-day returns, moving-average ratio, 20-day volatility, volume change, and RSI.

Walk-forward evaluation trains only on observations before each test block.

## Portfolio pipeline

The project calculates annualized expected returns, covariance/correlation matrices, 10,000 random portfolios, minimum-variance portfolio, maximum-Sharpe portfolio, and an efficient-frontier plot.

Default annual risk-free rate: 4%.

## Outputs

`results/metrics/` contains classification, backtest, and portfolio metrics. `results/figures/` contains the strategy-vs-buy-and-hold and efficient-frontier plots.

Do not put performance numbers on your resume until they come from a completed run of this exact pipeline.

Educational/research project only; not financial advice.
