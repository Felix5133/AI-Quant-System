"""Causal features and target directions after each completed bar."""

import numpy as np
import pandas as pd


def features(bars: pd.DataFrame) -> pd.DataFrame:
    """Use the same elapsed lookbacks for 15m, 1h and 4h validated bars."""
    index = bars.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or len(index) < 2:
        raise ValueError("expected at least two timezone-aware bars")
    step = index[1] - index[0]
    if step not in pd.to_timedelta(["15min", "1h", "4h"]) or not (
        index[1:] - index[:-1] == step
    ).all():
        raise ValueError("expected regular 15m, 1h or 4h bars")
    day = pd.Timedelta(days=1) // step
    close = bars["close"]
    if not np.isfinite(close).all() or (close <= 0).any() or np.isinf(bars["funding"]).any():
        raise ValueError("invalid close or funding")
    window = close.rolling(day)
    sigma = window.std(ddof=0)
    short = close.rolling(day // 2).mean()
    long = close.rolling(day * 2).mean()
    return pd.DataFrame({
        "momentum_24h": close / close.shift(day) - 1,
        "zscore_24h": (close - window.mean()) / sigma.where(sigma > 0),
        "trend_12h_48h": short / long - 1,
        "funding_last": bars["funding"].ffill(limit=day // 3 - 1),
    })


def signals(bars: pd.DataFrame) -> dict[str, pd.Series]:
    """Return directions only. The engine owns latency, sizing and fills."""
    f = features(bars)
    z = f["zscore_24h"]
    targets = {
        "buy_hold": pd.Series(1, index=bars.index),
        "momentum": np.sign(f["momentum_24h"]),
        "mean_reversion": -np.sign(z.where(z.abs() >= 1)),
        "trend_following": np.sign(f["trend_12h_48h"]),
        "funding_rate": -np.sign(f["funding_last"]),
    }
    return {name: series.fillna(0).astype("int8").rename(name)
            for name, series in targets.items()}
