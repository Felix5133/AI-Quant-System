"""Independent comparisons on sealed research outputs, without invoking scoring."""
import argparse
import json
from pathlib import Path
from math import erfc,sqrt

import numpy as np
import pandas as pd
from quant.research import digest
from quant.workflow import checked
from scripts.r3_audit import charges,reserves


def close(a,b,atol=1e-10):
    np.testing.assert_allclose(a,b,atol=atol,rtol=1e-12,equal_nan=False)


def verify(a,b):
    def manifest(root):
        req=json.loads((root/"request.json").read_bytes())
        if req["mode"]!="cn_r6_fixed" or req["id"]!=root.name or req["deploy"]:
            raise ValueError("unexpected request")
        files=json.loads((root/"complete.json").read_bytes())
        for name in files:
            checked(root,name)
        return req["parent"],req["source"],req["versions"],files
    if a.resolve()==b.resolve() or manifest(a)!=manifest(b):
        raise ValueError("require distinct identical runs")
    parent,_,_,files=manifest(a)
    original=Path("experiments")/parent
    plan=json.loads((a/"plan.json").read_bytes())
    for path,expected in plan["inputs"].items():
        if digest(Path(path))!=expected:
            raise ValueError("changed source "+path)
    if plan["deploy"] or plan["holdout"] or plan["paths"]!=28:
        raise ValueError("wrong scope")
    print("Identical files",len(files),a.name,b.name)
    universe=pd.read_parquet(checked(original,"sample.parquet"))
    market=Path("experiments")/json.loads((original/"request.json").read_bytes())["parent"]
    panel=pd.read_parquet(checked(market,"market.parquet"),columns=["pre_close","open","tradable","st"])
    daily=pd.read_parquet(a/"daily.parquet")
    orders=pd.read_parquet(a/"orders.parquet")
    targets=pd.read_parquet(a/"targets.parquet")
    features=pd.read_parquet(a/"features.parquet")
    keys=["band","date","code"]
    pd.testing.assert_frame_equal(universe[keys],features[keys])
    names={f"{band}/{model}/{cost}" for band in ["100-200","200-500"]
           for model in ["original",*"ABCDEF"] for cost in [1,2]}
    if (set(daily.strategy)!=names or set(orders.strategy)!=names or
            targets.duplicated(keys+["model"]).any() or not targets.weight.between(0,.050000001,inclusive="right").all()):
        raise ValueError("invalid family")
    z=targets.merge(universe[keys+["sector"]],how="left",validate="m:1")
    if z.sector.isna().any() or set(z.model)!={"original",*"ABCDEF"}:
        raise ValueError("unmapped stock or missing model")
    pool=universe.groupby(["band","date"],observed=True).sector.value_counts(normalize=True)
    for _,g in z.groupby("model"):
        close(g.groupby(["band","date","sector"],observed=True).weight.sum().reindex(pool.index),pool)
    days=panel.index.unique("date")
    ends=days[~days.to_period("M").duplicated(keep="last")]
    expected=ends[ends.searchsorted(orders.date,side="left")-1]
    if (not expected.equals(pd.DatetimeIndex(orders.signal_date)) or
            orders.duplicated(["strategy","date","code"]).any() or (orders.quantity<0).any()
            or orders.loc[orders.quantity==0,["notional","costs"]].ne(0).any().any()):
        raise ValueError("invalid orders")
    f=orders[orders.quantity>0].copy()
    price=panel.loc[pd.MultiIndex.from_frame(f[["date","code"]])]
    close(f.price,price.open)
    if not price.tradable.all() or (price.st.to_numpy() & f.side.eq("buy").to_numpy()).any():
        raise ValueError("invalid trading day")
    close(f.notional,f.quantity*f.price)
    mult=np.where(f.strategy.str.endswith("/2"),2,1)
    components=charges(f.notional,f.date,f.side.eq("sell"),mult)
    close(f[["commission","transfer","stamp","impact"]],components)
    close(f.costs,components.sum(axis=1))
    for cost in [1,2]:
        suffix="/"+str(cost)
        def label(frame):
            subset=frame[frame.strategy.str.endswith(suffix)].copy()
            subset["strategy"]=subset.strategy.str.replace("/", "-",regex=False)+("/double" if cost==2 else "/base")
            return subset
        reserves(panel,label(daily),label(f))
    monthly=pd.read_csv(a/"monthly.csv",index_col=0,parse_dates=True)
    summary=pd.read_csv(a/"summary.csv").set_index("strategy")
    old=pd.read_parquet(checked(original,"daily.parquet"))
    if len(summary)!=28 or (daily.cash<0).any() or not monthly.index.equals(ends[1:]):
        raise ValueError("coverage or cash")
    for k,g in daily.groupby("strategy"):
        x=g.set_index("date")
        if not x.index.equals(days):
            raise ValueError("incomplete sessions")
        close(x.equity,(1+x.returns).cumprod()*1e6,1e-6)
        close(x.equity.loc[ends].pct_change().iloc[1:],monthly[k])
        close(x.costs,f[f.strategy==k].groupby("date").costs.sum().reindex(days,fill_value=0))
        h=x.loc[:"2025"]
        s=summary.loc[k]
        close([s.net,s.annual,s.drawdown,s.fees,s.ytd,s.turnover_year],
              [h.equity.iloc[-1]/1e6-1,(h.equity.iloc[-1]/1e6)**(1/6)-1,h.drawdown.min(),
               h.costs.sum(),x.equity.iloc[-1]/h.equity.iloc[-1]-1,h.turnover.sum()/6])
        if k.endswith("/original/1"):
            ref=old[old.strategy.eq(k.split("/")[0]+"/timely")].set_index("date")
            pd.testing.assert_frame_equal(x.drop(columns="strategy"),ref.drop(columns="strategy"),check_exact=True)
    tests=json.loads((a/"statistics.json").read_bytes())
    p=[]
    for name,col in zip(tests["names"],tests["columns"]):
        y=(monthly[name+"/1"]-monthly[name.split("/")[0]+"/original/1"]).loc["2020":"2025"].to_numpy()
        r=y-y.mean()
        var=r@r+2*sum((1-j/4)*(r[j:]@r[:-j]) for j in range(1,4))
        p.append(erfc(abs(y.sum())/sqrt(2*var)))
        close(p[-1],col["hac_p"])
    if len(p)!=12:
        raise ValueError("incomplete tests")
    idx=np.argsort(p)
    by=np.sort(p)*12*sum(1/i for i in range(1,13))/np.arange(1,13)
    close([tests["columns"][i]["fdr_by"] for i in idx],np.minimum.accumulate(by[::-1])[::-1].clip(max=1))
    print("Targets, orders, fills, sessions, tests",len(z),len(orders),len(f),len(daily),len(p))
    print("PASS")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("a",type=Path)
    parser.add_argument("b",type=Path)
    args=parser.parse_args()
    verify(args.a,args.b)
