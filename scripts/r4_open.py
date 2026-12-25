"""Separate prior-inventory overnight marks from the remainder of first-day gaps."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from quant.workflow import attempt,checked
from quant.research import digest,save
from scripts.r3_audit import accounts,check_orders
from scripts.r4_attribution import RUN,ROOT,PERIODS,linking


def opening_effect(assets):
    if (not np.isfinite(assets[["actual","target","move"]]).all().all()
            or (assets[["actual","target"]]<0).any().any()
            or assets["move"].lt(-1).any()):
        raise ValueError("invalid opening inventory")
    return ((assets.actual-assets.target)*assets.move).groupby(
        [assets.strategy,assets.date]).sum()


def split(source,dest):
    save(dest/"plan.json",dict(parent=digest(source/"complete.json"),study=digest(RUN/"complete.json"),
        market=digest(ROOT/"complete.json"),code=digest(Path(__file__)),
        accounting=digest(Path("scripts/r3_audit.py")),deploy=False))
    monthly = pd.read_csv(checked(source,"monthly.csv"),parse_dates=["month"])
    panel = pd.read_parquet(checked(ROOT,"market.parquet"))
    days = panel.index.unique("date")
    ends = days[~days.to_period("M").duplicated(keep="last")]
    first = days[days.get_indexer(ends[:-1])+1]
    daily = pd.read_parquet(checked(RUN,"daily.parquet"))
    orders = pd.read_parquet(checked(RUN,"orders.parquet"))
    targets = pd.read_parquet(checked(RUN,"targets.parquet"))
    marks = accounts(panel,daily,check_orders(orders,targets),days,all_marks=True)
    marks = marks.rename(columns={"first_close":"date"})
    keys = ["strategy","date","code"]
    active = monthly.strategy.unique()
    prior = marks[marks.date.isin(ends[:-1])&marks.strategy.isin(active)].merge(
        daily[["strategy","date","equity"]],on=keys[:2],validate="m:1")
    prior["actual"] = prior.value/prior.equity
    assets = prior[keys+["actual"]].merge(targets[targets.strategy.isin(active)],
        on=keys,how="outer",validate="1:1").rename(columns={"weight":"target"}).fillna(0.)
    assets["opening"] = assets.date.map(dict(zip(ends[:-1],first)))
    closes = (panel.close*panel.factor).where(panel.tradable).unstack().ffill(limit=60).loc[ends[:-1]]
    ref = closes.stack(future_stack=True).rename("ref")
    quotes = panel.loc[(first,slice(None)),["open","factor","tradable","delisted"]]
    assets = assets.join(ref,on=["date","code"]).join(quotes,on=["opening","code"])
    if not assets.ref.gt(0).all() or assets.delisted.eq(True).any():
        raise ValueError("unresolved prior mark or exit")
    assets["move"] = (assets.open*assets.factor/assets.ref-1).where(assets.tradable.eq(True),0.)
    gaps = opening_effect(assets).rename("overnight").reset_index()
    assets["gross"] = (assets.target*(1+assets.move))
    shadow = assets.groupby(["strategy","date"]).gross.sum()
    capital = daily.set_index(["strategy","date"]).equity
    first_cash = daily[daily.date.isin(first)&daily.strategy.isin(active)].copy()
    first_cash["date"] = first_cash.date.map(dict(zip(first,ends[:-1])))
    first_cash = first_cash.set_index(["strategy","date"])
    # Restore fees already charged to isolate the cash left out of the market.
    idle = (first_cash.cash+first_cash.costs)/capital.loc[first_cash.index]
    gaps = gaps.join(idle.rename("idle"),on=["strategy","date"]).join(
        shadow.rename("target_open"),on=["strategy","date"])
    gaps["month"] = gaps.date.map(dict(zip(ends[:-1],ends[1:])))
    result = monthly.merge(gaps,how="left",on=["strategy","month"],validate="1:1")
    if len(result)!=332 or result.overnight.isna().any():
        raise ValueError("incomplete attribution")
    result["after_open"] = result.day1-result.overnight
    # Attribute uninvested cash at the target basket's opening-to-close return.
    price = (panel.close*panel.factor).where(panel.tradable).unstack().ffill(limit=60).loc[first]
    assets = assets.join(price.stack(future_stack=True).rename("closing"),on=["opening","code"])
    assets["end_value"] = assets.target*assets.closing/assets.ref
    if not np.isfinite(assets.end_value).all():
        raise ValueError("missing first close")
    target_end = assets.groupby(["strategy","date"]).end_value.sum()
    result = result.join(target_end.rename("target_end"),on=["strategy","date"])
    result["cash_effect"] = -result.idle*(result.target_end/result.target_open-1)
    result["other"] = result.after_open-result.cash_effect
    if not np.isfinite(result[["idle","cash_effect","other"]]).all().all():
        raise ValueError("invalid cash attribution")
    result.to_csv(dest/"opening.csv",index=False)
    summary=[]
    for name,frame in result.groupby("strategy"):
        for phase,(a,b) in PERIODS.items():
            x = frame.set_index("month").loc[a:b]
            totals = x[["overnight","after_open","cash_effect","other","day1"]].mul(linking(x.net,x.benchmark),axis=0).sum()
            np.testing.assert_allclose(totals.overnight+totals.after_open,totals.day1,atol=1e-12)
            summary.append(dict(strategy=name,phase=phase,**totals.to_dict()))
    out = pd.DataFrame(summary)
    out.to_csv(dest/"summary.csv",index=False)
    print(out.round(5).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    source=parser.parse_args().source
    with attempt(source,"cn_r4_open") as dest:
        split(source,dest)
