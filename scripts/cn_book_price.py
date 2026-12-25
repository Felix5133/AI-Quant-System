"""Frozen R16 book-to-market addition for the 200–500 research portfolio."""
import numpy as np
import pandas as pd

from scripts.r6_study import pct


def add_book_price(x, base):
    """Combine the four-factor score with the same-day industry rank of B/P."""
    if (not isinstance(base, pd.Series) or not x.index.is_unique
            or not x.index.equals(base.index) or x.empty
            or x[["band", "date", "sector", "new_report_date_known"]].isna().any().any()
            or not x.band.eq("200-500").all()):
        raise ValueError("misaligned book-to-market inputs")
    if not x.new_report_date_known.lt(x.date).all():
        raise ValueError("financials must be available before the signal")
    inputs = x[["new_book", "mv"]]
    if (inputs.isna().any().any() or not np.isfinite(inputs).all().all()
            or inputs.le(0).any().any() or base.isna().any()
            or not np.isfinite(base).all() or not base.between(0, 1).all()):
        raise ValueError("invalid book, capitalization or base score")
    ratio = x.new_book / x.mv
    if not np.isfinite(ratio).all() or ratio.le(0).any():
        raise ValueError("invalid book-to-market ratio")
    return ((4 * base + pct(x, ratio)) / 5).rename("book_price")
