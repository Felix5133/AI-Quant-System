"""Year-over-year trailing earnings change, scaled by current book equity."""
import numpy as np
import pandas as pd

from scripts.r3_filings import load_filings
from scripts.r3_study import exact


def growth(sample):
    """Match the exact fiscal quarter used by R3 and its prior-year counterpart."""
    ttm = exact(load_filings(), False).set_index(["code", "report_date"])
    x = sample.reset_index(drop=True)

    def lookup(dates):
        keys = pd.MultiIndex.from_arrays([x.code, dates])
        return ttm.reindex(keys).reset_index(drop=True)

    current = lookup(x.new_report_date)
    prior = lookup(x.new_report_date - pd.DateOffset(years=1))
    visible = current.available_date.lt(x.date)
    for field in ("profit", "book"):
        left, right = x["new_"+field], current[field]
        observed = visible & left.notna() & right.notna()
        if not left[observed].eq(right[observed]).all():
            raise ValueError("inconsistent current " + field)
    usable = (visible & prior.available_date.lt(x.date) & x.new_book.gt(0)
              & np.isfinite(x.new_book) & np.isfinite(x.new_profit)
              & np.isfinite(current.book) & np.isfinite(current.profit) & np.isfinite(prior.profit))
    value = (current.profit.where(usable)-prior.profit.where(usable))/x.new_book.where(usable)
    return value.set_axis(sample.index).rename("growth")
