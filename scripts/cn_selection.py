"""As-of, cross-sectional A-share selection. The strategy never sees forward labels."""
from hashlib import sha256
import numpy as np
import pandas as pd

BANDS = ["20-50", "50-100", "100-200", "200-500"]
FACTORS = ["quality", "value", "low_vol", "liquidity"]
RULES = ["control", *FACTORS, "equal", "buffer", "stress"]


def bucket(mv):
    return pd.cut(mv / 1e8, [20, 50, 100, 200, 500], labels=BANDS, right=False)


def attach(left, records, field, keys):
    """A late correction to an older period must not displace a newer period."""
    right = records[["code", "available_date", field, *keys]].dropna(
        subset=["available_date", field]).sort_values(["available_date", "code", field])
    if right.duplicated(["code", "available_date", field]).any():
        raise ValueError("ambiguous dated records")
    right = right[right[field].eq(right.groupby("code")[field].cummax())]
    if (right[field] > right.available_date).any():
        raise ValueError("record not yet effective")
    left = left.astype({"date": "datetime64[ns]"})
    right = right.astype({"available_date": "datetime64[ns]"})
    result = pd.merge_asof(left.sort_values("date"), right, by="code", left_on="date",
                           right_on="available_date", allow_exact_matches=False)
    return result.rename(columns={"available_date": field + "_known"})


def features(prices, amounts, signals):
    """Inputs are date by symbol, actual market calendar, NaN on suspensions."""
    r = prices.pct_change(fill_method=None)
    impact = r.abs() / amounts.where(amounts > 0)
    volatility = r.rolling(60, min_periods=55).std().loc[signals]
    adv = amounts.rolling(20, min_periods=18).median().loc[signals]
    amihud = impact.rolling(20, min_periods=18).mean().loc[signals]
    return pd.concat({k: v.stack(future_stack=True) for k, v in
                      [("vol", volatility), ("adv", adv), ("impact", amihud)]}, axis=1)


def score(monthly, financial, shares):
    frame = attach(monthly, shares, "end_date", ["shares"])
    frame["mv"] = frame.shares * frame.close
    frame["band"] = bucket(frame.mv)
    frame = attach(frame, financial, "report_date", ["roe", "ocfps", "eps", "bps", "profit"])
    age = (frame.date - frame.report_date).dt.days
    frame["age"] = age
    frame["liquid"] = (frame.tradable & ~frame.st & frame.band.notna() &
                       frame.vol.notna() & frame.impact.notna() & frame.adv.ge(1e7))
    cols = ["roe", "ocfps", "eps", "bps", "profit"]
    frame["eligible"] = (frame.liquid & age.between(1, 1095) & frame.bps.gt(0)
                         & np.isfinite(frame[cols]).all(axis=1))
    pool = frame.loc[frame.eligible].copy()
    if pool.empty:
        raise ValueError("no eligible stocks")
    def rank(s):
        return s.groupby([pool.date, pool.band], observed=True).rank(pct=True)
    pool["quality"] = (rank(pool.roe) + rank((pool.ocfps - pool.eps) / pool.bps)) / 2
    pool["value"] = rank(pool.profit / pool.mv)
    pool["low_vol"] = rank(-pool.vol)
    pool["liquidity"] = (rank(pool.adv) + rank(-pool.impact)) / 2
    pool["equal"] = pool[FACTORS].mean(axis=1)
    codes = pool.code.unique()
    pool["control"] = pool.code.map({c: sha256(("cn-v1/" + c).encode()).hexdigest() for c in codes})
    return frame, pool


def choose(pool, signals, rule):
    key = "equal" if rule in ("buffer", "stress") else rule
    if rule not in RULES:
        raise ValueError(rule)
    ordered = pool.sort_values(["date", key, "code"], ascending=[True, False, True])
    groups = {d: g.code.tolist() for d, g in ordered.groupby("date")}
    result = {}
    held = set()
    for date in signals:
        ranked = groups.get(date, [])
        keep = [c for c in ranked[:60] if c in held] if rule in ("buffer", "stress") else []
        picks = (keep + [c for c in ranked if c not in keep])[:30]
        result[date] = {c: 1/30 for c in picks}
        held = set(picks)
    return result

