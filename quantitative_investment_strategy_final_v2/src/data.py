from pathlib import Path
import pandas as pd

MSFT_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def _read_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError(f"{path} must contain a Date column.")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").drop_duplicates("Date")
    return df.set_index("Date")


def load_msft_csv(path):
    df = _read_csv(path)
    missing = [c for c in MSFT_COLUMNS[1:] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df[MSFT_COLUMNS[1:]].apply(pd.to_numeric, errors="coerce").dropna(subset=["Close"])


def load_portfolio_csv(path):
    df = _read_csv(path)
    if df.shape[1] < 2:
        raise ValueError(f"{path} must contain Date plus at least two asset columns.")
    return df.apply(pd.to_numeric, errors="coerce").dropna(how="all")


def download_msft_csv(path, start="2000-01-01"):
    import yfinance as yf
    data = yf.download("MSFT", start=start, auto_adjust=True, progress=False, actions=False)
    if data.empty:
        raise RuntimeError("Yahoo returned no MSFT data. Use the browser-download instructions in README.md.")
    if hasattr(data.columns, "levels"):
        data.columns = data.columns.get_level_values(0)
    data = data.reset_index()
    data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data[MSFT_COLUMNS].to_csv(path, index=False)


def download_portfolio_csv(path, tickers, start="2015-01-01"):
    import yfinance as yf
    data = yf.download(tickers, start=start, auto_adjust=True, progress=False, actions=False)
    if data.empty or not hasattr(data.columns, "levels"):
        raise RuntimeError("Yahoo returned no portfolio data. Use the browser-download instructions in README.md.")
    prices = data["Close"].reset_index()
    prices["Date"] = pd.to_datetime(prices["Date"]).dt.tz_localize(None)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, index=False)
