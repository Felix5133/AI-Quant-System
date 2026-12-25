"""Continuous research ID for the 2025-02-17 ticker change.
https://static.cninfo.com.cn/finalpage/2025-02-15/1222544408.PDF
"""
import pandas as pd

from scripts.cn_daily import CHECKS, ROOT, clean, verify
from scripts.cn_gap_hf import st_flags

OLD, NEW = "300114", "302132"
EFFECTIVE = pd.Timestamp("2025-02-17")


def linked_actions(actions):
    older = actions[(actions.code == OLD) & (actions.date < EFFECTIVE)]
    current = actions[(actions.code == NEW) & (actions.date >= EFFECTIVE)]
    # The feed inserts 1 on the rename date. Carry the old factor across the
    # administrative change. No future observation supplies the event-day value.
    reset = current[current.date == EFFECTIVE]
    if older.empty or reset.factor.tolist() != [1.]:
        raise ValueError("review changed ticker adjustment history")
    return pd.concat([older, current[current.date > EFFECTIVE]]).assign(code=NEW)


def renamed():
    for name in ("daily-complete.parquet", "adj_factor.parquet", "stock_basic.parquet"):
        verify(ROOT / name, CHECKS[name])
    prices = pd.read_parquet(ROOT / "daily-complete.parquet", filters=[("stock_code","=",NEW)],
                             columns=["date","stock_code","open","close","amount","volume"])
    prices = prices.rename(columns={"stock_code":"code"})
    historical = prices[["code","date"]].astype({"date":"datetime64[ns]"})
    historical.loc[historical.date < EFFECTIVE, "code"] = OLD
    prices = prices.loc[historical.date < "2026-01-01"].copy()
    prices["is_st"] = st_flags(historical.loc[prices.index])
    listing = pd.read_parquet(ROOT / "stock_basic.parquet",
                              columns=["stock_code","ipo_date","out_date"]).set_index("stock_code")
    listing = listing.apply(pd.to_datetime)
    if listing.loc[OLD,"out_date"] != EFFECTIVE or listing.loc[OLD,"ipo_date"] != listing.loc[NEW,"ipo_date"]:
        raise ValueError("unrecognized ticker history")
    actions = pd.read_parquet(ROOT / "adj_factor.parquet").rename(columns={
        "stock_code":"code", "back_factor":"factor", "ex_date":"date"})
    result = clean(prices, linked_actions(actions), listing)
    return result.loc[result.date >= "2018-01-01"].reset_index(drop=True)
