"""Recover prior inventory and opening remainders without next-day orders."""
from pathlib import Path
import numpy as np
import pandas as pd

from quant.research import digest,save
from quant.workflow import attempt,checked
from scripts.cn_execution import _round_lot
from scripts.r3_audit import accounts,check_orders
from scripts.r4_attribution import RUN, ROOT

REQUESTS = Path("experiments/1d7ad0bd235b44cfa3750f25c6b1bd7e")


def remaining(code, equity, weight, price, prior_value, ratio, filled):
    goal = _round_lot(code,equity*weight/price)
    shares = round(prior_value/price)
    if abs(shares*price-prior_value)>1e-5:
        raise ValueError("unverified share count")
    rest = round(goal*ratio)-int(np.floor(shares*ratio+1e-9))-filled
    if rest<=0:
        raise ValueError("not a pending buy")
    return rest


def run(dest):
    files = [p/"complete.json" for p in (RUN,ROOT,REQUESTS)]
    files.extend([Path(__file__),Path("scripts/r3_audit.py"),Path("scripts/cn_execution.py")])
    save(dest/"plan.json",dict(inputs={p.as_posix():digest(p) for p in files},deploy=False))
    market = pd.read_parquet(checked(ROOT,"market.parquet"))
    days = market.index.unique("date")
    first = days[(days.year==2026)&~days.to_period("M").duplicated()]
    orders = pd.read_parquet(checked(RUN,"orders.parquet"))
    targets = pd.read_parquet(checked(RUN,"targets.parquet"))
    daily = pd.read_parquet(checked(RUN,"daily.parquet"))
    inventory = accounts(market,daily,check_orders(orders,targets),days,all_marks=True)
    opening = orders[orders.date.isin(first)&orders.strategy.str.endswith("/timely")]
    buy = opening[opening.side.eq("buy")&opening.status.isin(["cash","partial"])].copy()
    requests = pd.read_csv(checked(REQUESTS,"requests.csv"),dtype={"code":str},parse_dates=["date"])
    pd.testing.assert_frame_equal(requests,buy[["date","code"]].sort_values(["date","code"]).reset_index(drop=True))
    sales = opening[opening.side.eq("sell")]
    budget = (sales.notional-sales.costs).groupby([sales.strategy,sales.date]).sum()
    x = buy.join(budget.rename("budget"),on=["strategy","date"])
    x = x.join(targets.set_index(["strategy","date","code"]).weight,on=["strategy","signal_date","code"])
    x = x.join(daily.set_index(["strategy","date"]).equity,on=["strategy","signal_date"])
    x = x.join(inventory.set_index(["strategy","first_close","code"]).value,on=["strategy","signal_date","code"])
    x["value"] = x.value.fillna(0.)
    x = x.join(market[["close","factor","amount"]].add_prefix("prev_"),on=["signal_date","code"])
    x = x.join(market[["pre_close","factor","close","open","st","tradable"]],on=["date","code"])
    if (len(budget)!=22 or x.st.any() or not x.tradable.all() or not x.price.eq(x.open).all()
            or not x[["weight","equity","budget","prev_amount","pre_close"]].gt(0).all().all()):
        raise ValueError("incomplete or invalid opening")
    x["remainder"] = [remaining(r.code,r.equity,r.weight,r.prev_close,r.value,
                                r.factor/r.prev_factor,r.quantity) for r in x.itertuples()]
    x["capacity"] = (x.prev_amount*.001-x.notional).clip(lower=0)
    x[["strategy","signal_date","date","code","budget","equity","remainder","capacity",
       "open","pre_close","close","status"]].to_parquet(dest/"pending.parquet",index=False)
    print(x.groupby("strategy").remainder.agg(["size","sum"]))


if __name__=="__main__":
    with attempt(RUN,"r5_pending") as dest:
        run(dest)
