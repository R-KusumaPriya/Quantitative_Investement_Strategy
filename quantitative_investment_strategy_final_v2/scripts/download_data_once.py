from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import download_msft_csv, download_portfolio_csv
DATA = ROOT / "data"
print("Optional one-time downloader. If Yahoo rate-limits you, use the browser-download links in README.md instead.")
download_msft_csv(DATA / "msft_prices.csv")
download_portfolio_csv(DATA / "portfolio_prices.csv", ["MSFT", "AAPL", "NVDA", "AMZN", "GOOGL"])
