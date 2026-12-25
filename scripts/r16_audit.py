"""Offline reconciliation of R16 inputs, timing, fees, reserves and replications."""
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
    np.testing.assert_array_equal(features.book_price, sample.new_book/sample.mv)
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
    if len(result)!=16:
        raise ValueError("incomplete trial family")
    print(result.sum(numeric_only=True).to_dict())
    result.to_csv(dest/"audit.csv",index=False)
    files = [a/"complete.json",b/"complete.json",Path(__file__),Path("scripts/r3_audit.py"),
             Path("scripts/r3_filings.py")]
    save(dest/"source.json",dict(holdout=False,deploy=False,inputs={str(p):digest(p) for p in files}))


if __name__=="__main__":
    a,b = map(Path,sys.argv[1:])
    with attempt(a,"r16_audit") as folder:
        run(a,b,folder)
