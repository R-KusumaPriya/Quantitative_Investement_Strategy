from pathlib import Path
import json, sys
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_msft_csv, load_portfolio_csv
from src.features import FEATURE_COLUMNS, add_features
from src.model import classifier_metrics, walk_forward_predict
from src.backtest import backtest_probability_strategy
from src.portfolio import annualized_statistics, random_portfolios, select_optimal_portfolios

DATA, RESULTS = ROOT / "data", ROOT / "results"
FIGURES, METRICS = RESULTS / "figures", RESULTS / "metrics"
MSFT_FILE, PORTFOLIO_FILE = DATA / "msft_prices.csv", DATA / "portfolio_prices.csv"
BUY_THRESHOLD, TRANSACTION_COST, RISK_FREE_RATE = 0.70, 0.001, 0.04
INITIAL_TRAIN_SIZE, RETRAIN_EVERY, PORTFOLIO_SIMULATIONS = 756, 21, 10_000


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def require_data():
    missing = [p.name for p in [MSFT_FILE, PORTFOLIO_FILE] if not p.exists()]
    if missing:
        print("\nMissing local data files: " + ", ".join(missing))
        print("\nThis pipeline is LOCAL-DATA-FIRST, so it will not hit Yahoo Finance automatically.")
        print("See README.md for the required CSV formats and browser-download links.")
        print("After placing the CSVs in data/, run: python scripts/run_pipeline.py")
        raise SystemExit(1)


def main():
    require_data()
    FIGURES.mkdir(parents=True, exist_ok=True); METRICS.mkdir(parents=True, exist_ok=True)
    print("Loading local MSFT data...")
    featured = add_features(load_msft_csv(MSFT_FILE))
    print("Running walk-forward Random Forest...")
    predictions = walk_forward_predict(featured, FEATURE_COLUMNS, INITIAL_TRAIN_SIZE, RETRAIN_EVERY)
    cls = classifier_metrics(predictions["target"], predictions["buy_probability"], BUY_THRESHOLD)
    print("Backtesting probability-based BUY signals...")
    backtest, bt = backtest_probability_strategy(predictions["Close"], predictions["buy_probability"], BUY_THRESHOLD, TRANSACTION_COST, RISK_FREE_RATE)
    predictions.to_csv(METRICS / "walk_forward_predictions.csv")
    save_json(cls, METRICS / "classification_metrics.json"); save_json(bt, METRICS / "backtest_metrics.json")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(backtest.index, backtest["price"], label="MSFT")
    buys = backtest["buy_signal"].eq(1)
    axes[0].scatter(backtest.index[buys], backtest.loc[buys, "price"], marker="^", s=20, label="BUY")
    axes[0].set_title("MSFT Price and Probability-Based BUY Signals"); axes[0].legend()
    axes[1].plot(backtest.index, backtest["strategy_equity"], label="ML strategy")
    axes[1].plot(backtest.index, backtest["benchmark_equity"], label="Buy & hold")
    axes[1].set_title("Out-of-Sample Equity Curve"); axes[1].legend()
    fig.tight_layout(); fig.savefig(FIGURES / "strategy_vs_buy_hold.png", dpi=160); plt.close(fig)
    print("Loading local portfolio data...")
    prices = load_portfolio_csv(PORTFOLIO_FILE).dropna()
    _, expected, covariance, correlation = annualized_statistics(prices)
    simulations = random_portfolios(expected, covariance, PORTFOLIO_SIMULATIONS, RISK_FREE_RATE)
    min_var, max_sharpe = select_optimal_portfolios(simulations)
    simulations.to_csv(METRICS / "portfolio_simulations.csv", index=False)
    expected.to_csv(METRICS / "expected_returns.csv"); covariance.to_csv(METRICS / "covariance_matrix.csv"); correlation.to_csv(METRICS / "correlation_matrix.csv")
    save_json({"risk_free_rate": RISK_FREE_RATE, "simulations": PORTFOLIO_SIMULATIONS, "minimum_variance": min_var.to_dict(), "maximum_sharpe": max_sharpe.to_dict()}, METRICS / "portfolio_summary.json")
    fig = plt.figure(figsize=(10, 7)); scatter = plt.scatter(simulations["risk"], simulations["return"], c=simulations["sharpe"], s=5, alpha=0.35); plt.colorbar(scatter, label="Sharpe ratio")
    plt.scatter(min_var["risk"], min_var["return"], marker="*", s=180, label="Minimum variance"); plt.scatter(max_sharpe["risk"], max_sharpe["return"], marker="*", s=180, label="Maximum Sharpe")
    plt.xlabel("Annualized volatility"); plt.ylabel("Annualized expected return"); plt.title("Markowitz Portfolio Simulation"); plt.legend(); fig.tight_layout(); fig.savefig(FIGURES / "efficient_frontier.png", dpi=160); plt.close(fig)
    print("\nCLASSIFICATION"); [print(f"{k}: {v}") for k, v in cls.items()]
    print("\nBACKTEST"); [print(f"{k}: {v}") for k, v in bt.items()]
    print("\nMAXIMUM SHARPE PORTFOLIO\n", max_sharpe.to_string())
    print("\nMINIMUM VARIANCE PORTFOLIO\n", min_var.to_string())
    print("\nAll results written to", RESULTS)


if __name__ == "__main__": main()
