"""Post-replay cash, fees, entry coverage and completion checks."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.r3_audit import charges, reserves
from scripts.r12_stress import FIRST, ORIGINAL, MARKET
from scripts.r13_study import BAND


def coverage(targets, buys, book):
    """Compare cumulative entry principal to signal NAV times new target weights."""
    indexed = targets.set_index(["date","code"]).weight
    prior = indexed.rename_axis(["signal_date","code"]).reset_index()
    dates = pd.DatetimeIndex(sorted(targets.date.unique()))
    prior["previous"] = prior.signal_date.map(pd.Series(dates,index=dates).shift())
    mask = ~pd.MultiIndex.from_frame(prior[["previous","code"]]).isin(indexed.index)
    new = prior[mask].copy()
    new["target"] = new.weight*new.signal_date.map(book.equity)
    if not np.isfinite(new.target).all() or new.target.min() <= 0:
        raise ValueError("invalid target principal")
    spend = buys[buys.side.eq("buy") & buys.quantity.gt(0)].copy()
    spend["session"] = book.index.get_indexer(spend.date)-book.index.get_indexer(spend.signal_date)
    if spend.session.le(0).any():
        raise ValueError("early purchase")
    keys = ["signal_date","code"]
    out = new.set_index(keys)[["target"]]
    for day in (1,2):
        cash = spend[spend.session.le(day)].groupby(keys).notional.sum()
        out[f"spent{day}"] = cash.reindex(out.index,fill_value=0.)
        out[f"covered{day}"] = np.minimum(out[f"spent{day}"],out.target)
    monthly = out.groupby(level=0).sum()
    return monthly.div(monthly.target,axis=0).drop(columns="target")


def run(a,b,dest):
    if a.resolve()==b.resolve() or digest(a/"complete.json")!=digest(b/"complete.json"):
        raise ValueError("matching runs required")
    for folder in (a,b):
        for name in ("orders","daily","entries","allocation","exposure"):
            checked(folder,name+".parquet")
        for name in ("summary.csv","annual.csv","plan.json"):
            checked(folder,name)
    orders = pd.read_parquet(checked(a,"orders.parquet"))
    daily = pd.read_parquet(checked(a,"daily.parquet"))
    targets = pd.read_parquet(checked(FIRST,"targets.parquet"))
    model = BAND+"/"+"+".join(ORIGINAL[BAND])
    targets = targets[targets.model.eq(model) & (targets.date<"2025-12-01")]
    panel = pd.read_parquet(checked(MARKET,"market.parquet"), columns=["pre_close"])
    results = []
    for (cost,label), group in orders.groupby(["cost","model"]):
        book = daily[daily.cost.eq(cost) & daily.model.eq(label)]
        key = BAND+("/double" if cost==2 else "/timely")
        fills = group[group.quantity.gt(0)].copy()
        np.testing.assert_allclose(fills.notional, fills.price*fills.quantity, rtol=0, atol=1e-8)
        expected = charges(fills.notional, fills.date, fills.side.eq("sell"), cost)
        np.testing.assert_allclose(expected, fills[["commission","transfer","stamp","impact"]],
                                   rtol=0, atol=1e-8)
        reserves(panel,book.assign(strategy=key),fills.assign(strategy=key))
        monthly = coverage(targets, group, book.set_index("date"))
        if len(monthly)!=72:
            raise ValueError("missing months")
        results.append(monthly.assign(cost=cost,model=label))
    data = pd.concat(results)
    data.to_csv(dest/"monthly.csv")
    print(data.groupby(["cost","model"]).mean().to_string())
    files = [a/"complete.json",b/"complete.json",FIRST/"complete.json",MARKET/"complete.json",
             Path("scripts/r13_audit.py"),Path("scripts/r3_audit.py")]
    save(dest/"source.json",dict(deploy=False,holdout=False,inputs={str(p):digest(p) for p in files}))


if __name__ == "__main__":
    a,b = map(Path,sys.argv[1:])
    with attempt(a,"r13_audit") as folder:
        run(a,b,folder)
