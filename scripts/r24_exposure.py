"""Measured valuation tilts at first session closes, using prior signal ranks."""
import numpy as np
import pandas as pd

from scripts.cn_window import holdings


def exposure(panel, book, log, x):
    """Weight by matched invested value. Double top requires both centered ranks > .25."""
    days = book.index
    if (not days.is_unique or not days.is_monotonic_increasing or
            not x.index.is_unique or x.duplicated(["date", "code"]).any() or
            x[["date", "code", "sector"]].isna().any().any() or
            not np.isfinite(x[["new_profit", "new_book", "mv"]]).all().all() or
            x[["mv", "new_book"]].le(0).any().any()):
        raise ValueError("invalid valuation sample or dates")
    months = days.to_period("M")
    first = days[~months.duplicated()][1:]
    signals = days[~months.duplicated(keep="last")][:-1]
    if (not len(signals) or not (first.to_period("M") == signals.to_period("M")+1).all()
            or not pd.DatetimeIndex(x.date.unique()).sort_values().equals(signals)):
        raise ValueError("missing or misaligned month-end signal")

    ratios = pd.DataFrame(dict(ep=x.new_profit/x.mv, bp=x.new_book/x.mv))
    if not np.isfinite(ratios).all().all():
        raise ValueError("nonfinite valuation ratio")
    groups = [x.date, x.sector]
    groups = ratios.groupby(groups)
    n = groups.transform("size")
    ranks = groups.rank(method="average").sub((n+1)/2, axis=0).div(n, axis=0)
    ranks["double_top"] = (ranks.ep > .25) & (ranks.bp > .25)
    ranks.index = pd.MultiIndex.from_frame(x[["date", "code"]])
    inventory = holdings(panel, book, log)
    rows = []
    for signal, day in zip(signals, first):
        values = pd.Series(inventory[day], dtype=float)
        part = ranks.loc[signal].reindex(values.index).dropna()
        matched = values.loc[part.index]
        if (not np.isfinite(values).all() or (values <= 0).any() or matched.empty):
            raise ValueError("no valid matched holdings")
        w = matched / matched.sum()
        ep, bp = w.dot(part.ep), w.dot(part.bp)
        rows.append(dict(date=day, signal_date=signal, coverage=matched.sum()/values.sum(),
                         ep=ep, bp=bp, value=(ep+bp)/2,
                         double_top=w.dot(part.double_top.astype(float))))
    return pd.DataFrame(rows)
