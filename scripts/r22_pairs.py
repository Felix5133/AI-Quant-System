"""Paired R22 contrasts. Positive signed ES and drawdown deltas mean less loss."""
import numpy as np
import pandas as pd

from scripts.r19_tail import _es
from scripts.r7_prune import historical


MODELS = ("base1", "base2", "base3", "gap1", "gap2", "gap3")
PAIRS = (("gap1","gap2"), ("gap3","gap2"), ("base1","base2"), ("base3","base2"),
         ("gap1","base1"), ("gap2","base2"), ("gap3","base3"))


def compare(books):
    """Match costs, calendar and circular bootstrap indices before differencing."""
    keys = {f"200-500/{k}/{cost}" for cost in (1, 2) for k in MODELS}
    if set(books) != keys:
        raise ValueError("unexpected strategy family")
    daily = {}
    for key, book in books.items():
        d = book.index
        if not isinstance(d, pd.DatetimeIndex) or not d.is_unique or not d.is_monotonic_increasing:
            raise ValueError("invalid dates")
        x = book.loc["2020":"2025", ["returns", "equity", "drawdown", "turnover", "costs"]]
        if daily and not reference.equals(x.index):
            raise ValueError("misaligned dates")
        if len(x)<20 or not np.isfinite(x).all().all() or (x.equity<=0).any():
            raise ValueError("invalid daily observations")
        reference = x.index
        daily[key] = x

    n = len(reference)
    starts = np.random.default_rng(19019).integers(n, size=(2000, (n+19)//20, 1))
    indices = ((starts+np.arange(20)) % n).reshape(2000, -1)[:, :n]
    rows = []
    for cost in (1, 2):
        metrics, es, draws, turns = {}, {}, {}, {}
        for model in MODELS:
            x = daily[f"200-500/{model}/{cost}"]
            metrics[model] = historical(x)
            r = x.returns.to_numpy()
            es[model], draws[model] = _es(r), _es(r[indices])
            # Same six-year denominator as historical(), with synchronized daily draws.
            turns[model] = x.turnover.to_numpy()[indices].sum(axis=1)/6
        for left, right in PAIRS:
            turn_lo, turn_hi = np.quantile(turns[left]-turns[right], [.025, .975])
            lo, hi = np.quantile(draws[left]-draws[right], [.025, .975])
            diffs = {k+"_delta": metrics[left][k]-metrics[right][k]
                     for k in ("annual", "turnover", "fees", "drawdown")}
            rows.append(dict(cost=cost, left=left, right=right,
                             es_delta=es[left]-es[right], lo=lo, hi=hi, **diffs,
                             turn_lo=turn_lo, turn_hi=turn_hi))
    return pd.DataFrame(rows)
