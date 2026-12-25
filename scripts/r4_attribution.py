"""Post-trade diagnostics on frozen local ledgers. No signal generation."""
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.r3_study import ROOT, BANDS
from scripts import r4_ic, r4_risk

RUN = Path("experiments/adaf5b549c3947e9bd0c888be0e2427c")
PERIODS = {"history":("2020","2025"), "seen":("2026-01","2026-09"),
           "new":("2026-10","2026-11"), "ytd":("2026-01","2026-11")}
PARTS = ["allocation","selection","implementation","cost"]


def linking(net, benchmark):
    if not net.index.equals(benchmark.index) or not net.index.is_monotonic_increasing or not net.index.is_unique:
        raise ValueError("misaligned months")
    if not np.isfinite([net,benchmark]).all() or min(net.min(),benchmark.min()) < -1:
        raise ValueError("invalid returns")
    before = (1+net).cumprod().shift(fill_value=1)
    after = (1+benchmark).iloc[::-1].cumprod().shift(fill_value=1).iloc[::-1]
    return before*after


def constituents(pool, targets):
    x = pool.merge(targets[["date","code","weight"]],on=["date","code"],how="left",validate="1:1")
    if x.weight.count()!=len(targets) or not targets.weight.gt(0).all():
        raise ValueError("target not in eligible pool")
    x["weight"] = x.weight.fillna(0)
    np.testing.assert_allclose(x.groupby("month").weight.sum(),1,atol=1e-12,rtol=0)
    x["pool_weight"] = 1/x.groupby("month").code.transform("size")
    industry = x.groupby(["month","sector"]).gain.transform("mean")
    x["allocation"] = (x.weight-x.pool_weight)*industry
    x["selection"] = x.weight*(x.gain-industry)
    x["target"] = x.weight*x.gain
    return x


def outcomes(sample):
    data = pd.read_parquet(checked(ROOT,"market.parquet"),
                           columns=["close","factor","tradable","delisted"])
    marks = (data.close*data.factor).where(data.tradable).mask(data.delisted,0).unstack()
    ends = marks.index[~marks.index.to_period("M").duplicated(keep="last")]
    marks = marks.ffill(limit=60)
    levels = marks.loc[ends]
    gain = (levels.shift(-1).fillna(0)/levels.where(levels>0)-1).iloc[:-1]
    x = sample.join(gain.stack(future_stack=True).rename("gain"),on=["date","code"])
    x["month"] = x.date.map(dict(zip(ends[:-1],ends[1:])))
    if x.month.isna().any() or not np.isfinite(x.gain).all() or len(ends)!=84:
        raise ValueError("incomplete outcomes")
    return x,marks


def execution_days(stocks, ledger, marks, frame):
    """Compare realized and target P&L on identical month-start capital."""
    daily = ledger.set_index("date")
    if not daily.index.equals(marks.index):
        raise ValueError("missing session")
    gross = daily.equity.diff()+daily.costs
    rows = []
    for month,group in stocks[stocks.weight.gt(0)].groupby("month"):
        signal = group.date.drop_duplicates().item()
        if signal.to_period("M")+1!=month.to_period("M"):
            raise ValueError("wrong holding month")
        prices = marks.loc[signal:month,group.code].fillna(0)
        if prices.iloc[0].min()<=0 or len(prices)<3:
            raise ValueError("invalid start price or short window")
        shadow = prices.div(prices.iloc[0]).to_numpy() @ group.weight.to_numpy()
        actual = gross.loc[prices.index[1:]].to_numpy()/daily.at[signal,"equity"]
        gap = actual-np.diff(shadow)
        rows.append((month,gap[0],gap[1],gap[2:].sum()))
    parts = pd.DataFrame(rows,columns=["month","day1","day2","later"]).set_index("month")
    np.testing.assert_allclose(parts.sum(axis=1),frame.implementation,atol=1e-12,rtol=0)
    return parts


def decompose(stocks, ledger, monthly, key):
    frame = stocks.groupby("month")[["allocation","selection","target"]].sum()
    frame["benchmark"] = stocks.groupby("month").gain.mean()
    np.testing.assert_allclose(frame.benchmark,monthly[key.split("/")[0]+"/pool"],atol=1e-12)
    np.testing.assert_allclose(frame.allocation,0,atol=1e-12)
    np.testing.assert_allclose(frame.selection+frame.benchmark,frame.target,atol=1e-12)
    groups = ledger.groupby(ledger.date.dt.to_period("M"))
    equity = groups.equity.last()
    if not equity.index[1:].equals(frame.index.to_period("M")) or not frame.index.equals(monthly.index):
        raise ValueError("calendar mismatch")
    frame["net"] = equity.pct_change().iloc[1:].to_numpy()
    np.testing.assert_allclose(frame.net,monthly[key],atol=1e-12)
    frame["cost"] = -(groups.costs.sum()/equity.shift()).iloc[1:].to_numpy()
    frame["implementation"] = frame.net-frame.cost-frame.target
    return frame


def summarize(frame, stocks, risk, key, phase, start, stop):
    part = frame.loc[start:stop]
    scale = linking(part.net,part.benchmark)
    values = part[PARTS].mul(scale,axis=0).sum()
    net,base = (1+part.net).prod()-1,(1+part.benchmark).prod()-1
    np.testing.assert_allclose(values.sum(),net-base,atol=1e-12,rtol=0)
    picks = stocks[stocks.month.isin(part.index)&stocks.weight.gt(0)].copy()
    picks["contribution"] = picks.selection*picks.month.map(scale)
    by_sector = picks.groupby("sector").contribution.sum()
    np.testing.assert_allclose(by_sector.sum(),values.selection,atol=1e-12,rtol=0)
    row = dict(strategy=key,phase=phase,months=len(part),net=net,benchmark=base,
               excess=net-base,**values.to_dict())
    row.update(part[["day1","day2","later"]].mul(scale,axis=0).sum().to_dict())
    if part.index.isin(risk.index).all():
        model = risk.loc[part.index]
        np.testing.assert_allclose(model.beta_effect+model.residual,part.net-part.benchmark,atol=1e-12)
        row.update(beta=model.beta.mean(),beta_effect=model.beta_effect.dot(scale),
                   residual=model.residual.dot(scale))
    return row,by_sector,picks.groupby("code").contribution.sum()


def run(dest):
    files = [RUN/"complete.json",ROOT/"complete.json",Path("docs/SPEC/CN_ROUND4.md"),
             Path(__file__),Path(r4_ic.__file__),Path(r4_risk.__file__),Path("scripts/r3_study.py")]
    save(dest/"plan.json",dict(inputs={p.name:digest(p) for p in files[2:]},
        market=digest(files[1]),study=digest(files[0]),deploy=False,holdout=False))
    monthly = pd.read_csv(checked(RUN,"monthly.csv"),index_col=0,parse_dates=True)
    daily = pd.read_parquet(checked(RUN,"daily.parquet"))
    targets = pd.read_parquet(checked(RUN,"targets.parquet"))
    pool,marks = outcomes(pd.read_parquet(checked(RUN,"sample.parquet")))
    ic = r4_ic.analyze(pool)
    risk = r4_risk.analyze(monthly)
    ic.to_csv(dest/"ic.csv",index=False)
    risk.to_csv(dest/"risk.csv",index=False)
    rows,frames,industries,names = [],{},{},{}
    for b in BANDS:
        for rule in ("timely","retain"):
            key = b+"/"+rule
            stocks = constituents(pool[pool.band.eq(b)],targets[targets.strategy.eq(key)])
            ledger = daily[daily.strategy.eq(key)].sort_values("date")
            base = decompose(stocks,ledger,monthly,key)
            frames[key] = base.join(execution_days(stocks,ledger,marks,base))
            model = risk[risk.band.eq(b)&risk.rule.eq(rule)].set_index("month")
            for phase,(start,stop) in PERIODS.items():
                row,sector,code = summarize(frames[key],stocks,model,key,phase,start,stop)
                rows.append(row)
                industries[key,phase],names[key,phase] = sector,code
    details = pd.concat(frames,names=["strategy"]).reset_index()
    details.to_csv(dest/"monthly.csv",index=False)
    details["excess"] = details.net-details.benchmark
    details["period"] = np.where(details.month.dt.year<2026,"history","ytd")
    details["direction"] = np.where(details.benchmark>0,"up","nonpositive")
    details.groupby(["strategy","period","direction"]).excess.agg(["size","mean"]).to_csv(dest/"direction.csv")
    for label,data in [("sector",industries),("stock",names)]:
        pd.concat(data,names=["strategy","phase"]).to_csv(dest/(label+".csv"))
    table = pd.DataFrame(rows)
    table.to_csv(dest/"summary.csv",index=False)
    print(table[table.phase.eq("ytd")].round(5).to_string(index=False))


if __name__=="__main__":
    with attempt(RUN,"cn_r4_attribution") as root:
        run(root)
