"""Offline reconciliation of R20 inputs, timing, fees, reserves and replications."""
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
from scripts.r20_entry import SOURCE, BAND, MODELS
from scripts.cn_relative import seats


def exclusions(root,sample):
    f = pd.read_parquet(checked(root,"flags.parquet"))
    src = pd.read_parquet(checked(SOURCE,"features.parquet"))
    src = src[src.band.eq(BAND)].reset_index(drop=True)
    pd.testing.assert_frame_equal(f[["date","code"]],src[["date","code"]])
    pd.testing.assert_series_equal(f.sector,sample.sector.reset_index(drop=True))
    for day,g in f.groupby("date"):
        quota = seats(g.groupby("sector").size())
        for sector,part in g.groupby("sector"):
            for col in ("gap","downside"):
                valid = src.loc[part.index].dropna(subset=[col])
                n = min(len(valid)//5,len(part)-quota[sector])
                top = valid.sort_values([col,"code"],ascending=[False,True]).head(n)
                if set(top.code)!=set(part.loc[part[col],"code"]):
                    raise ValueError("wrong risk threshold")
    targets = pd.read_parquet(checked(root,"targets.parquet"))
    actual = pd.read_parquet(checked(root,"held.parquet"))
    keys = ["strategy","date","code"]
    z = targets.merge(actual.assign(held=True),on=keys,how="left",validate="1:1")
    z = z.merge(f,on=["date","code"],validate="m:1",how="left")
    if z[["gap","downside","sector"]].isna().any().any():
        raise ValueError("unknown target")
    budgets = z.groupby(["date","sector","strategy"]).weight.sum().unstack()
    np.testing.assert_allclose(budgets.sub(budgets.iloc[:,0],axis=0),0,atol=1e-12)
    for name,g in z.groupby("strategy"):
        m = name.split("/")[1]
        if m=="base":
            continue
        risk = m.removeprefix("entry_")
        bad = g.gap|g.downside if risk=="both" else g[risk]
        if m.startswith("entry_"):
            bad &= g.held.isna()
        if bad.any():
            raise ValueError("prohibited target")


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
    sample = sample[sample.band.eq(BAND)]
    exclusions(a,sample)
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
    expected = {f"{b}/{m}/{c}" for b in [BAND] for m in MODELS for c in (1,2)}
    if set(result.strategy)!=expected or set(orders.strategy)!=expected:
        raise ValueError("incomplete trial family")
    print(result.sum(numeric_only=True).to_dict())
    result.to_csv(dest/"audit.csv",index=False)
    files = [a/"complete.json",b/"complete.json",Path(__file__),Path("scripts/r3_audit.py"),
             Path("scripts/r3_filings.py")]
    save(dest/"source.json",dict(holdout=False,deploy=False,inputs={str(p):digest(p) for p in files}))


if __name__=="__main__":
    a,b = map(Path,sys.argv[1:])
    with attempt(a,"r20_audit") as folder:
        run(a,b,folder)
