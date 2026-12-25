"""Post-replay industry-relative rank correlations for fixed round-three signals."""
import numpy as np
import pandas as pd

from scripts.cn_relative import BANDS
from scripts.r3_study import rank_scores


def analyze(pool):
    """Pool centered within-sector percentile ranks across names, separately by month and band."""
    keys = ["band", "month"]
    group = keys + ["sector"]
    fields = ["new_profit", "new_book", "new_cash", "mv", "adv", "impact", "vol", "gain"]
    if (pool.empty or pool[group+["date","code"]].isna().any().any()
            or not pool.band.isin(BANDS).all() or pool.duplicated(["month","code"]).any()
            or not (pool.month.dt.to_period("M") == pool.date.dt.to_period("M")+1).all()
            or pool.groupby("month").date.nunique().gt(1).any()
            or not np.isfinite(pool[fields]).all().all()
            or pool[["mv","new_book"]].le(0).any().any()):
        raise ValueError("invalid round-three IC panel")
    records = []
    for (band,month), part in pool.groupby(keys, observed=True, sort=True):
        size = part.groupby("sector").code.transform("size")
        x = part.loc[size.gt(1)].reset_index(drop=True)
        record = dict(band=band, month=month, names=len(x), sectors=x.sector.nunique())
        combo,quality = rank_scores(x,band,"new","sector")

        def rank(series):
            return series.groupby(x.sector).rank(method="average", pct=True)

        # Center integer midranks first to keep a tied group exactly zero.
        def centered(series):
            g = series.groupby(x.sector)
            n = g.transform("size")
            return (g.rank(method="average")-(n+1)/2)/n

        scores = dict(low_vol=-x.vol, quality=quality, value=x.new_profit/x.mv,
                      liquidity=(rank(x.adv)+rank(-x.impact))/2, combo=combo)
        y = centered(x.gain)
        for name,score in scores.items():
            z = centered(score)
            scale = np.sqrt((z @ z)*(y @ y))
            record[name] = (z @ y)/scale if scale else np.nan
        records.append(record)
    return pd.DataFrame(records)
