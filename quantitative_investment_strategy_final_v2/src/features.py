import numpy as np

FEATURE_COLUMNS = [
    "return_1d", "return_5d", "return_20d", "ma_ratio",
    "volatility_20d", "volume_change", "rsi_14"
]


def add_features(df):
    out = df.copy()
    close = out["Close"]
    volume = out["Volume"]
    out["return_1d"] = close.pct_change()
    out["return_5d"] = close.pct_change(5)
    out["return_20d"] = close.pct_change(20)
    ma20 = close.rolling(20).mean()
    out["ma_ratio"] = close / ma20 - 1.0
    out["volatility_20d"] = out["return_1d"].rolling(20).std()
    out["volume_change"] = volume.pct_change()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100 - 100 / (1 + rs)
    out["target"] = (close.shift(-1) > close).astype(float)
    out.iloc[-1, out.columns.get_loc("target")] = np.nan
    return out.dropna().copy()
