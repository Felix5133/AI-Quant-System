"""Offline reconciliation of R18 inputs, timing, fees, reserves and replications."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.r3_audit import quarters, charges, reserves
from scripts.r3_filings import load_filings
from scripts.r7_prune import R3, MARKET


from scripts.cn_daily import load_year
from scripts.r7_prune import ORIGINAL

NAMES = ["trend","oversold","pressure","resilience"]


def recalculate(sample,features):
    keys = ["date","code","band"]
    pd.testing.assert_frame_equal(sample[keys].reset_index(drop=True),features[keys])
    cols = ["close","factor","tradable","amount"]
    panel = pd.read_parquet(checked(MARKET,"market.parquet"),columns=cols)
    warm = load_year(2019)
    warm = warm[warm.date.between("2019-08-01","2019-12-30")].copy()
    warm["tradable"] = ~warm.suspended
    history = pd.concat([warm.set_index(["date","code"])[cols],panel])
    history = history[history.tradable]
    px = (history.close*history.factor).unstack()
    cash = history.amount.unstack()
    for day,g in features.groupby("date"):
        p = px.loc[:day].tail(60)[g.code]
        a = cash.reindex(index=p.index[-20:],columns=g.code).where(lambda z:z>0)
        changes = p.diff().tail(20)
        moves = changes.tail(14)
        ups = moves.clip(lower=0).sum(min_count=14)
        downs = -moves.clip(upper=0).sum(min_count=14)
        size = ups+downs
        check = pd.DataFrame(dict(
            trend=3*p.tail(20).sum(min_count=20)/p.sum(min_count=60)-1,
            oversold=(-100*ups/size).mask(size==0,-50),
            pressure=(a*np.sign(changes)).sum(min_count=20)/a.sum(min_count=20),
            resilience=(p/p.cummax()).min(skipna=False)-1))
        np.testing.assert_allclose(g[NAMES],check[NAMES],atol=1e-10,rtol=1e-10)


def run(a,b,dest):
    if a.resolve()==b.resolve() or digest(a/"complete.json")!=digest(b/"complete.json"):
        raise ValueError("matching replications required")
    for root in (a,b):
        for name in json.loads((root/"complete.json").read_bytes()):
            checked(root,name)
    for path,sha in json.loads(checked(a,"plan.json").read_bytes())["inputs"].items():
        if digest(Path(path))!=sha:
            raise ValueError("changed source")
    sample = pd.read_parquet(checked(R3,"sample.parquet"))
    quarters(sample,"new",load_filings().set_index(["code","report_date"]))
    features = pd.read_parquet(checked(a,"features.parquet"))
    recalculate(sample,features)
    print("stock months",len(sample),"report age in days",
          (sample.date-sample.new_report_date).dt.days.quantile([.5,.95,1]).to_dict())
    panel = pd.read_parquet(checked(MARKET,"market.parquet"),columns=["open","pre_close"])
    orders = pd.read_parquet(checked(a,"orders.parquet"))
    daily = pd.read_parquet(checked(a,"daily.parquet")).reset_index()
    rows = []
    for name,book in daily.groupby("strategy"):
        cost = int(name.split("/")[-1])
        label = "audit/"+("double" if cost==2 else "normal")
        group = orders[orders.strategy.eq(name)]
        dates = pd.DatetimeIndex(book.date)
        ends = dates[~dates.to_period("M").duplicated(keep="last")]
        pos = ends.searchsorted(group.date,side="left")-1
        if ((pos<0).any() or not group.date.isin(dates).all()
                or group.duplicated(["date","code"]).any()
                or not np.array_equal(ends[pos],group.signal_date)):
            raise ValueError("invalid fills")
        fills = group[group.quantity.gt(0)]
        prices = panel.open.reindex(pd.MultiIndex.from_frame(fills[["date","code"]]))
        np.testing.assert_array_equal(fills.price,prices)
        np.testing.assert_allclose(fills.notional,fills.quantity*fills.price,rtol=0,atol=1e-8)
        fees = charges(fills.notional,fills.date,fills.side.eq("sell"),cost)
        np.testing.assert_allclose(fees,fills[["commission","transfer","stamp","impact"]],rtol=0,atol=1e-8)
        sums = pd.Series(fees.sum(axis=1),index=fills.date).groupby(level=0).sum()
        np.testing.assert_allclose(sums.reindex(dates,fill_value=0.),book.costs,rtol=0,atol=1e-7)
        reserves(panel,book.assign(strategy=label),fills.assign(strategy=label))
        rows.append(dict(strategy=name,days=len(book),orders=len(group),fills=len(fills)))
    result = pd.DataFrame(rows)
    expected = {f"{b}/{m}/{c}" for b in ORIGINAL for m in ["base",*NAMES] for c in (1,2)}
    if set(result.strategy)!=expected or set(orders.strategy)!=expected:
        raise ValueError("incomplete trial family")
    print(result.sum(numeric_only=True).to_dict())
    result.to_csv(dest/"audit.csv",index=False)
    files = [a/"complete.json",b/"complete.json",Path(__file__),Path("scripts/r3_audit.py"),
             Path("scripts/r3_filings.py")]
    save(dest/"source.json",dict(holdout=False,deploy=False,inputs={str(p):digest(p) for p in files}))


if __name__=="__main__":
    a,b = map(Path,sys.argv[1:])
    with attempt(a,"r18_audit") as folder:
        run(a,b,folder)
