"""Paired downside diagnostics for frozen historical portfolios."""
import numpy as np
import pandas as pd


def _es(values):
    """Signed mean of the worst ceil(n/20) daily returns."""
    k = (values.shape[-1]+19)//20
    return np.partition(values, k-1, axis=-1)[..., :k].mean(axis=-1)


def summarize(books):
    if not books:
        raise ValueError("empty trial family")
    daily = {}
    for key, book in books.items():
        dates = book.index
        if not isinstance(dates, pd.DatetimeIndex) or not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("invalid dates")
        x = book.loc["2020":"2025", ["returns", "cash", "equity"]]
        if daily and not x.index.equals(reference):
            raise ValueError("misaligned dates")
        if len(x)<20 or not np.isfinite(x).all().all() or (x.equity<=0).any():
            raise ValueError("invalid daily observations")
        reference = x.index
        daily[key] = x

    n = len(reference)
    starts = np.random.default_rng(19019).integers(n, size=(2000, (n+19)//20, 1))
    indices = ((starts+np.arange(20)) % n).reshape(2000, -1)[:, :n]
    draws, rows = {}, []
    for key, x in daily.items():
        draws[key] = _es(x.returns.to_numpy()[indices])
    for key, x in daily.items():
        band, _, cost = key.split("/")
        base = f"{band}/base/{cost}"
        if base not in daily:
            raise ValueError("missing matched baseline")
        lo, hi = np.quantile(draws[key]-draws[base], [.025, .975])
        es = _es(x.returns.to_numpy())
        rows.append(dict(strategy=key, es05=es, exposure=(1-x.cash/x.equity).mean(),
                         worst=x.returns.min(), es_delta=es-_es(daily[base].returns.to_numpy()),
                         lo=lo, hi=hi))
    return pd.DataFrame(rows)
