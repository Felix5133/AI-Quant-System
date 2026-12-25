"""Join the reproduced history to the new nine-month window without changing the baseline."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from quant.workflow import checked
from scripts.ashare_indices import load_indices
from scripts.cn_extension import load_extra, load_share_history
from scripts.cn_financial import load_financial
from scripts.cn_relative import BANDS, panel_scores, trailing
from scripts.cn_selection import features, score


def extend(base, calendar):
    extra = load_extra()
    extra["tradable"] = ~extra.suspended
    extra["delisted"] = False
    new = extra.rename(columns={"is_st":"st"}).set_index(["date","code"])[base.columns]
    roster = pd.read_parquet(Path("data/ashare/daily/stock_basic.parquet")).set_index("stock_code")
    ends = pd.to_datetime(roster.out_date).dropna()
    ends = ends[ends.between("2026-01-01",calendar[-1])]
    idx = pd.MultiIndex.from_arrays([calendar[calendar.searchsorted(ends)],ends.index],names=base.index.names)
    if len(idx.intersection(new.index)):
        raise ValueError("trading observation after exit")
    removed = pd.DataFrame(index=idx, columns=base.columns[:5],dtype=float)
    panel = pd.concat([base,new,removed.assign(delisted=True,tradable=False,st=False)]).sort_index()
    if not panel.index.is_unique or not panel.index.unique("date").equals(calendar):
        raise ValueError("calendar or duplicate key")
    return panel


def build(source, root):
    from scripts.cn_quarter import load_quarter, load_seed
    from scripts.cn_industry import load_industry
    market = load_indices()["000300"].close.loc["2019-12-31":"2026-09-30"]
    calendar = market.index
    ends = calendar[~calendar.to_period("M").duplicated(keep="last")]
    signals = ends[:-1]
    panel = extend(pd.read_parquet(checked(source,"history.parquet")),calendar)
    prior = pd.read_parquet(checked(source,"universe.parquet"))
    new_dates = signals[signals>"2025-11-30"]
    window = panel.loc["2025-08":]
    adj = (window.close*window.factor).where(window.tradable).unstack()
    amount = window.amount.where(window.tradable).unstack()
    raw = window.loc[(new_dates,slice(None)),["close","tradable","st"]]
    monthly = raw.join(features(adj,amount,new_dates)).reset_index()
    financial = load_financial(all_reports=True)
    floor = pd.to_datetime((financial.report_date.dt.year+2).astype(str)+"-05-01")
    financial["available_date"] = financial.available_date.mask(financial.available_date<floor,floor)
    _, newest = score(monthly,financial,load_share_history())
    original = pd.concat([prior,newest.drop(columns="control")],ignore_index=True)
    original = original[original.band.isin(BANDS)].copy()
    original["control"] = original.code.map({s:sha256(("cn-v1/"+s).encode()).hexdigest()
                                               for s in original.code.unique()})
    filings = pd.concat([load_seed(),load_quarter()],ignore_index=True)
    all_names, sample = panel_scores(original,trailing(filings),load_industry())
    if ((sample.classified>=sample.date).any() or (sample.period_end_known>=sample.date).any()
            or len(signals)!=81 or sample.duplicated(["date","code"]).any()):
        raise ValueError("invalid timing")
    all_names.groupby(["date","band"],observed=True).agg(
        original=("code","size"), classified=("has_sector","sum"),
        reports=("has_quarter","sum"), matched=("matched","sum")).to_csv(root/"coverage.csv")
    sample.drop(columns="control").to_parquet(root/"sample.parquet",index=False)
    # Evaluation only. Never join forward labels to the selection inputs.
    marks = (panel.close*panel.factor).where(panel.tradable).mask(panel.delisted,0)
    marks = marks.unstack().ffill(limit=60).loc[ends]
    forward = (marks.shift(-1).fillna(0)/marks.where(marks>0)-1).loc[signals].stack(future_stack=True)
    realized = sample.join(forward.rename("ret"),on=["date","code"])
    if not np.isfinite(realized.ret).all():
        raise ValueError("unpriced sample")
    benchmark = realized.groupby(["date","band"],observed=True).ret.mean().unstack().loc[signals]
    benchmark.index = ends[1:]
    benchmark["market"] = market.loc[ends].pct_change().iloc[1:]
    benchmark.to_csv(root/"benchmarks.csv")
    return panel,all_names,sample,signals,benchmark


def holdings(panel,ledger,orders):
    """Independently reconstruct marked positions and check every close against cash."""
    trades = orders.loc[orders.quantity.gt(0)].copy()
    trades["delta"] = trades.quantity.where(trades.side=="buy",-trades.quantity)
    trade_map = {d:dict(zip(g.code,g.delta)) for d,g in trades.groupby("date")}
    qty, mark, factor, missing = {}, {}, {}, {}
    idx = panel.index
    prices, ratios = panel.close.to_numpy(),panel.factor.to_numpy()
    active, gone = panel.tradable.to_numpy(),panel.delisted.to_numpy()
    ids = {c:i for i,c in enumerate(idx.levels[1])}
    sessions = ledger.index
    starts = np.searchsorted(idx.codes[0],idx.levels[0].get_indexer(sessions))
    lookup = np.empty(len(ids),dtype=int)
    output, sums = {}, []
    save_days = set(sessions[~sessions.to_period("M").duplicated()])
    for d,a,b in zip(sessions,starts,[*starts[1:],len(panel)]):
        lookup.fill(-1)
        lookup[idx.codes[1][a:b]] = np.arange(a,b)
        changes = trade_map.get(d,{})
        for c in sorted(set(qty)|set(changes)):
            i = lookup[ids[c]]
            if i<0 or not active[i]:
                if c in changes:
                    raise ValueError("halted fill")
                missing[c] = missing.get(c,0)+1
                if missing[c]>60 or (i>=0 and gone[i]):
                    qty.pop(c,None)
                continue
            missing[c] = 0
            n = qty.get(c,0)
            if n:
                n = int(np.floor(n*(ratios[i]/factor[c])+1e-9))
            n += changes.get(c,0)
            if n<0:
                raise ValueError("short inventory")
            mark[c],factor[c] = prices[i],ratios[i]
            if n:
                qty[c] = n
            else:
                qty.pop(c,None)
        values = {c:n*mark[c] for c,n in qty.items()}
        sums.append(sum(values.values()))
        if d in save_days:
            output[d] = values
    np.testing.assert_allclose(sums,ledger.equity-ledger.cash,atol=1e-6)
    return output


def exposures(key, universe, sample, plan, values, ledger):
    result = []
    by_day = {d:g.set_index("code").industry.to_dict() for d,g in universe.groupby("date")}
    for day, g in sample.groupby("date"):
        if day not in plan:
            continue
        first = ledger.index[ledger.index.get_loc(day)+1]
        target = g.industry.value_counts(normalize=True).to_dict()
        for label, weights in [("target",plan[day]),("first_close",values[first])]:
            mix = {}
            for c,v in sorted(weights.items()):
                industry = by_day[day].get(c)
                if pd.isna(industry):
                    industry = "unmapped"
                mix[industry] = mix.get(industry,0)+v
            total = sum(mix.values())
            diff = [abs(mix.get(j,0)/total-target.get(j,0)) for j in sorted(set(target)|set(mix))]
            result.append((key,day,first,label,len(mix),max(diff),sum(diff)/2))
    return result

