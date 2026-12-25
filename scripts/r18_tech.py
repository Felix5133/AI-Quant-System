"""Single-factor additions on frozen equity universes; offline research only."""
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.statistics import evaluate
from quant.workflow import attempt, checked
from scripts.ashare_indices import ROOT as INDEX, load_indices
from scripts.cn_daily import load_year
from scripts.r4_attribution import outcomes
from scripts.r6_study import pct, plans
from scripts.r7_light import verify
from scripts.r7_prune import MARKET, ORIGINAL, R3, score, historical, replay, holdings
from scripts.r12_stress import FIRST, SECOND, annual_pairs

FACTORS = ("trend", "oversold", "pressure", "resilience")


def factors(x, prices, amounts):
    if (not prices.index.is_unique or not prices.index.is_monotonic_increasing
            or not prices.columns.is_unique or not x.date.isin(prices.index).all()
            or not x.index.is_unique or x.duplicated(["date","code"]).any()
            or not prices.index.equals(amounts.index)
            or not prices.columns.equals(amounts.columns)):
        raise ValueError("misaligned panel")
    out = pd.DataFrame(index=x.index, columns=FACTORS, dtype=float)
    for day, g in x.groupby("date"):
        end = prices.index.get_loc(day)+1
        if end < 60:
            raise ValueError("missing warm-up calendar")
        px = prices.iloc[end-60:end].loc[:,g.code].to_numpy(dtype=float)
        amt = amounts.iloc[end-20:end].loc[:,g.code].to_numpy(dtype=float)
        if np.isinf(px).any() or (px<=0).any() or np.isinf(amt).any() or (amt<0).any():
            raise ValueError("invalid market input")
        out.loc[g.index,"trend"] = px[-20:].mean(axis=0)/px.mean(axis=0)-1
        out.loc[g.index,"resilience"] = (px/np.maximum.accumulate(px,axis=0)-1).min(axis=0)
        changes = np.diff(px[-21:],axis=0)
        moves = changes[-14:]
        total = np.abs(moves).sum(axis=0)
        ratio = np.divide(moves.clip(min=0).sum(axis=0),total,
                          out=np.full_like(total,.5),where=total!=0)
        out.loc[g.index,"oversold"] = -100*ratio
        valid = (amt>0).all(axis=0)
        out.loc[g.index[valid],"pressure"] = (
            (np.sign(changes[:,valid])*amt[:,valid]).sum(axis=0)/amt[:,valid].sum(axis=0))
    return out


def scores(x, band, raw):
    if not x.index.equals(raw.index) or not x.band.eq(band).all():
        raise ValueError("misaligned band")
    base = score(x,ORIGINAL[band])
    result = {"base":base}
    for name in FACTORS:
        result[name] = (4*base+pct(x,raw[name]))/5
    return pd.DataFrame(result)


def diagnostics(frame):
    rows = []
    for (band,month),g in frame.groupby(["band","month"],observed=True):
        for name in FACTORS:
            valid = g.dropna(subset=[name])
            part = valid[valid.groupby("sector").code.transform("size")>1]
            fields = [name,"gain","base","low_vol"]
            groups = part.groupby("sector")[fields]
            n = groups.transform("size")
            centered = groups.rank(pct=True).sub((n+1)/(2*n),axis=0)
            cor = centered.corr()[name]
            rows.append(dict(band=band,month=month,factor=name,coverage=len(valid)/len(g),
                names=len(part),rank_ic=cor.gain,base_corr=cor.base,vol_corr=cor.low_vol))
    return pd.DataFrame(rows)


def run(dest):
    selected = verify(FIRST,SECOND)
    paths = [p/"complete.json" for p in (R3,MARKET,FIRST,SECOND)]
    paths.extend([INDEX/"manifest.json",Path("scripts/ashare_indices.py")])
    paths += [Path(p) for p in ("docs/SPEC/CN_ROUND18.md","scripts/r18_tech.py",
        "scripts/r7_light.py","scripts/r12_stress.py","scripts/r4_attribution.py",
        "scripts/cn_daily.py","data/ashare/daily/manifest.json","quant/statistics.py","scripts/r6_study.py","scripts/r7_prune.py")]
    save(dest/"plan.json",dict(inputs={str(p):digest(p) for p in paths}, factors=FACTORS,
        weight=.2,costs=[1,2],paths=20,holdout=False,deploy=False))
    sample = pd.read_parquet(checked(R3,"sample.parquet"))
    panel = pd.read_parquet(checked(MARKET,"market.parquet"))
    days = panel.index.unique("date")
    ends = days[~days.to_period("M").duplicated(keep="last")]
    warm = load_year(2019)
    warm = warm[warm.date.between("2019-08-01","2019-12-30")].copy()
    warm["tradable"] = ~warm.suspended
    cols = ["close","factor","tradable","amount"]
    history = pd.concat([warm.set_index(["date","code"])[cols],panel[cols]])
    prices = (history.close*history.factor).where(history.tradable).unstack()
    if not prices.index.equals(load_indices()["000300"].loc["2019-08-01":days[-1]].index):
        raise ValueError("incomplete market calendar")
    raw = factors(sample,prices,history.amount.where(history.tradable).unstack())
    del prices,history,warm
    ref = pd.read_parquet(checked(FIRST,"daily.parquet"))
    orders = pd.read_parquet(checked(FIRST,"orders.parquet"))
    monthly, books, logs, weights, rows, yearly = {}, {}, {}, [], [], []
    raw["base"] = np.nan
    for band, active in ORIGINAL.items():
        if tuple(selected[band]["active"]) != active:
            raise ValueError("changed baseline")
        x = sample[sample.band.eq(band)]
        sc = scores(x,band,raw.loc[x.index])
        raw.loc[x.index,"base"] = sc.base
        for model,plan in plans(x,sc).items():
            if len(plan)!=83 or not pd.DatetimeIndex(plan).equals(ends[:-1]):
                raise ValueError("missing signals")
            weights.extend((band,model,d,c,w) for d,g in plan.items() for c,w in g.items())
            for cost in (1,2):
                key = f"{band}/{model}/{cost}"
                book, log = replay(panel,plan,cost=cost)
                holdings(panel,book,log)
                if model=="base":
                    prior = band+"/"+"+".join(active)+"/"+str(cost)
                    old = ref[ref.strategy.eq(prior)].set_index("date")
                    pd.testing.assert_frame_equal(book,old[book.columns],check_exact=True,check_freq=False)
                    oldlog = orders.loc[orders.strategy.eq(prior),log.columns].reset_index(drop=True)
                    pd.testing.assert_frame_equal(log,oldlog,check_exact=True)
                books[key],logs[key] = book,log
                monthly[key] = book.equity.loc[ends].pct_change(fill_method=None).iloc[1:]
                base = books[f"{band}/base/{cost}"]
                yearly.append(annual_pairs(base,book).assign(strategy=key))
                rows.append(dict(strategy=key,**historical(book),
                    seen_2026=book.equity.iloc[-1]/book.loc["2025"].equity.iloc[-1]-1))
                print(key,flush=True)
    m = pd.DataFrame(monthly)
    diff = pd.DataFrame({b+"/"+k:m[f"{b}/{k}/1"]-m[f"{b}/base/1"]
                         for b in ORIGINAL for k in FACTORS}).loc["2020":"2025"]
    if diff.shape != (72,8):
        raise ValueError("invalid test family")
    stats = evaluate(diff.to_numpy())
    stats.update(names=list(diff),means=diff.mean().tolist())
    save(dest/"statistics.json",stats)
    pool,_ = outcomes(sample)
    scored = sample[["date","code","band"]].join(raw)
    evaluated = pool.merge(scored,on=["date","code","band"],validate="1:1")
    evaluated["low_vol"] = -evaluated.vol
    ic = diagnostics(evaluated[evaluated.month.dt.year.le(2025)])
    if len(ic)!=72*8 or not np.isfinite(ic[["rank_ic","base_corr","vol_corr"]]).all().all():
        raise ValueError("incomplete factor diagnostics")
    ic.to_csv(dest/"ic.csv",index=False)
    scored.to_parquet(dest/"features.parquet",index=False)
    pd.DataFrame(weights,columns=["band","model","date","code","weight"]).to_parquet(
        dest/"targets.parquet",index=False)
    pd.DataFrame(rows).to_csv(dest/"summary.csv",index=False)
    pd.concat(yearly).to_csv(dest/"annual.csv",index_label="year")
    m.to_csv(dest/"monthly.csv")
    for name,table in [("daily",books),("orders",logs)]:
        pd.concat(table,names=["strategy"]).reset_index(level=0).to_parquet(dest/(name+".parquet"))


if __name__=="__main__":
    with attempt(FIRST,"r18_tech") as folder:
        run(folder)
