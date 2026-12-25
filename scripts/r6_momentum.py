"""Trailing adjusted return between t-6 and t-1 exchange month ends."""
import numpy as np
import pandas as pd

from quant.workflow import checked
from scripts.ashare_indices import load_indices
from scripts.cn_daily import load_year
from scripts.r3_study import ROOT


def _measure(sample, quotes, ends):
    if not sample.date.isin(ends).all() or not quotes.index.is_unique:
        raise ValueError("invalid signal dates or duplicate prices")
    month = sample.date.dt.to_period("M")
    calendar = pd.Series(ends,index=ends.to_period("M"))
    active = quotes.loc[quotes.tradable,["close","factor"]]
    if not (np.isfinite(active) & active.gt(0)).all().all():
        raise ValueError("invalid adjusted price")
    adjusted = active.close*active.factor

    def level(lag):
        keys = pd.MultiIndex.from_arrays([(month-lag).map(calendar),sample.code])
        return adjusted.reindex(keys).to_numpy()

    return pd.Series(level(1)/level(6)-1,index=sample.index,name="momentum")


def momentum(sample):
    """No stale stock-level substitution when the month-end quote is absent."""
    calendar = load_indices()["000300"].loc["2019-06":].index
    ends = calendar[~calendar.to_period("M").duplicated(keep="last")]
    warm = load_year(2019)
    warm = warm[warm.date.isin(ends[ends<"2019-12-31"])].copy()
    warm["tradable"] = ~warm.suspended
    cols = ["close","factor","tradable"]
    panel = pd.read_parquet(checked(ROOT,"market.parquet"),columns=cols,
                            filters=[("date","in",ends[ends>="2019-12-31"].tolist())])
    quotes = pd.concat([warm.set_index(["date","code"])[cols],panel])
    return _measure(sample,quotes,ends)
