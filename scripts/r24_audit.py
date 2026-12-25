"""Offline reconciliation of R24 inputs, timing, fees, reserves and replications."""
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
from scripts.r20_entry import SOURCE, BAND
from scripts.r20_positions import held
from scripts.cn_relative import seats


WEIGHTS = {"v40":(120,120,120), "v30":(140,90,90), "v25":(150,75,75),
           "v20":(160,60,60), "ep15":(150,90,60), "bp15":(150,60,90)}
MODELS = tuple(WEIGHTS)
EXPECTED = {f"{BAND}/{m}/{c}" for m in MODELS for c in (1,2)}


def midrank(values):
    values = np.asarray(values,dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite rank input")
    ordered = np.sort(values)
    low = np.searchsorted(ordered,values,side="left")
    high = np.searchsorted(ordered,values,side="right")
    return (low+high+1)/(2*len(values))


def recompute(x):
    quality = (midrank(x.new_profit/x.new_book)+midrank((x.new_cash-x.new_profit)/x.new_book))/2
    low_vol = midrank(-x.vol)
    liquidity = (midrank(x.adv)+midrank(-x.impact))/2
    ep = midrank(x.new_profit/x.mv)
    bp = midrank(x.new_book/x.mv)
    non_value = quality+low_vol+liquidity
    result = {"v40": (non_value+ep+bp)/5}
    for key,(other,we,wb) in WEIGHTS.items():
        if key!="v40":
            result[key] = (non_value*other+ep*we+bp*wb)/600
    return result


def exclusions(root,sample):
    f = pd.read_parquet(checked(root,"flags.parquet"))
    src = pd.read_parquet(checked(SOURCE,"features.parquet"))
    src = src[src.band.eq(BAND)].reset_index(drop=True)
    pd.testing.assert_frame_equal(f[["date","code"]],src[["date","code"]])
    pd.testing.assert_series_equal(f.sector,sample.sector.reset_index(drop=True))
    pd.testing.assert_frame_equal(f[["date","code"]],sample[["date","code"]].reset_index(drop=True))
    if (not sample.new_report_date_known.lt(sample.date).all()
            or not np.isfinite(sample[["new_book","mv"]]).all().all()
            or sample[["new_book","mv"]].le(0).any().any()):
        raise ValueError("invalid book-price inputs")
    sample = sample.reset_index(drop=True)
    scores = pd.read_parquet(checked(root,"scores.parquet"))
    keys = ["date","code","sector"]
    pd.testing.assert_frame_equal(scores[keys],f[keys])
    values = scores[list(MODELS)].to_numpy()
    months = {}
    for day,g in f.groupby("date"):
        sectors = []
        quota = seats(g.groupby("sector").size())
        for sector,part in g.groupby("sector"):
            for col in ("gap","downside"):
                valid = src.loc[part.index].dropna(subset=[col])
                n = min(len(valid)//5,len(part)-quota[sector])
                top = valid.sort_values([col,"code"],ascending=[False,True]).head(n)
                if set(top.code)!=set(part.loc[part[col],"code"]):
                    raise ValueError("wrong risk threshold")
            idx = part.index.to_numpy()
            ranks = recompute(sample.iloc[idx])
            np.testing.assert_array_equal(values[idx],np.column_stack(list(ranks.values())))
            codes = part.code.to_numpy()
            gap = part.gap.to_numpy()
            orders = {}
            for model,rank in ranks.items():
                order = np.lexsort((codes,-rank))
                orders[model] = list(zip(codes[order],gap[order]))
            seats_n = quota[sector]
            sectors.append((seats_n,len(part)/len(g)/seats_n,orders))
        months[day] = sectors
    targets = pd.read_parquet(checked(root,"targets.parquet"))
    actual = pd.read_parquet(checked(root,"held.parquet"))
    for t in (targets,actual):
        if (set(t.strategy)!=EXPECTED or t.duplicated(["strategy","date","code"]).any()
                or not t.date.isin(months).all()):
            raise ValueError("invalid allocation records")
    evidence = {(k,d):set(g.code) for (k,d),g in actual.groupby(["strategy","date"])}
    for name,z in targets.groupby("strategy"):
        model = name.split("/")[1]
        prior = set()
        if set(z.date)!=set(months):
            raise ValueError("missing allocation dates")
        for day,t in z.groupby("date"):
            actual_codes = evidence.get((name,day),set())
            expected = {}
            for n,weight,orders in months[day]:
                eligible = [c for c,gap in orders[model] if not gap or c in actual_codes]
                # A stable priority sort preserves original score order within both tiers.
                priority = {c for i,c in enumerate(eligible) if i<2*n and c in prior}
                chosen = sorted(eligible,key=lambda c:c not in priority)[:n]
                if len(chosen)!=n:
                    raise ValueError("missing seats")
                expected.update(dict.fromkeys(chosen,weight))
            if set(t.code)!=set(expected):
                raise ValueError(f"incorrect retention or entry filter {name} {day}")
            np.testing.assert_allclose(t.weight,t.code.map(expected),rtol=0,atol=1e-12,equal_nan=False)
            prior = set(expected)
    return months,evidence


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
    months,evidence = exclusions(a,sample)
    print("stock months",len(sample),"report age in days",
          (sample.date-sample.new_report_date).dt.days.quantile([.5,.95,1]).to_dict())
    panel = pd.read_parquet(checked(MARKET,"market.parquet"),columns=["open","pre_close","close","factor","tradable","delisted"])
    orders = pd.read_parquet(checked(a,"orders.parquet"))
    daily = pd.read_parquet(checked(a,"daily.parquet")).reset_index()
    rows = []
    for name,book in daily.groupby("strategy"):
        cost = int(name.split("/")[-1])
        label = "audit/"+("double" if cost==2 else "normal")
        group = orders[orders.strategy.eq(name)]
        dates = pd.DatetimeIndex(book.date)
        ends = dates[~dates.to_period("M").duplicated(keep="last")]
        reconstructed = held(panel,book.set_index("date"),group)
        if (set(ends[:-1])!=set(months)
                or any(reconstructed[d]!=evidence.get((name,d),set()) for d in months)):
            raise ValueError("invalid month-end inventory")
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
    if set(result.strategy)!=EXPECTED or set(orders.strategy)!=EXPECTED:
        raise ValueError("incomplete trial family")
    print(result.sum(numeric_only=True).to_dict())
    result.to_csv(dest/"audit.csv",index=False)
    files = [a/"complete.json",b/"complete.json",Path(__file__),Path("scripts/r3_audit.py"),
             Path("scripts/r3_filings.py"),Path("scripts/r20_positions.py"),Path("scripts/r7_prune.py")]
    save(dest/"source.json",dict(holdout=False,deploy=False,inputs={str(p):digest(p) for p in files}))


if __name__=="__main__":
    a,b = map(Path,sys.argv[1:])
    with attempt(a,"r24_audit") as folder:
        run(a,b,folder)
