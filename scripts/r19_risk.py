"""Single-factor additions on frozen equity universes; offline research only."""
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.statistics import evaluate
from quant.workflow import attempt, checked
from scripts.ashare_indices import ROOT as INDEX, load_indices
from scripts.cn_daily import load_year
from scripts.r19_tail import summarize
from scripts.r19_filter import plans
from scripts.r7_light import verify
from scripts.r7_prune import MARKET, ORIGINAL, R3, score, historical, replay, holdings
from scripts.r12_stress import FIRST, SECOND, annual_pairs

FACTORS = ("downside","expansion","gap","unstable")


def factors(x, prices, amounts, gaps):
    if (not prices.index.is_unique or not prices.index.is_monotonic_increasing
            or not prices.columns.is_unique or not x.date.isin(prices.index).all()
            or not x.index.is_unique or x.duplicated(["date","code"]).any()
            or any(not prices.index.equals(z.index) or not prices.columns.equals(z.columns)
                   for z in (amounts,gaps))):
        raise ValueError("misaligned panel")
    out = pd.DataFrame(index=x.index,columns=FACTORS,dtype=float)
    for day,g in x.groupby("date"):
        end = prices.index.get_loc(day)+1
        if end < 61:
            raise ValueError("missing warm-up")
        px,amt,gap = [z.iloc[end-n:end].loc[:,g.code].to_numpy(dtype=float)
                      for z,n in [(prices,61),(amounts,20),(gaps,20)]]
        if (any(np.isinf(z).any() for z in (px,amt,gap))
                or (px<=0).any() or (amt<0).any() or (gap<=-1).any()):
            raise ValueError("invalid input")
        r = px[1:]/px[:-1]-1
        old = r[:40].std(axis=0)
        out.loc[g.index,"downside"] = np.sqrt(np.mean(np.minimum(r,0)**2,axis=0))
        out.loc[g.index,"expansion"] = r[40:].std(axis=0)/np.where(old>0,old,np.nan)
        out.loc[g.index,"gap"] = np.abs(gap).max(axis=0)
        valid = (amt>0).all(axis=0)
        cash = amt[:,valid]
        out.loc[g.index[valid],"unstable"] = cash.std(axis=0)/cash.mean(axis=0)
    return out


def run(dest):
    selected = verify(FIRST,SECOND)
    paths = [p/"complete.json" for p in (R3,MARKET,FIRST,SECOND)]
    paths.extend([INDEX/"manifest.json",Path("scripts/ashare_indices.py")])
    paths += [Path(p) for p in ("docs/SPEC/CN_ROUND19.md","scripts/r19_risk.py",
        "scripts/r7_light.py","scripts/r12_stress.py","scripts/r19_filter.py","scripts/r19_tail.py","scripts/r3_execution.py","scripts/cn_relative.py",
        "scripts/cn_daily.py","data/ashare/daily/manifest.json","quant/statistics.py","scripts/r6_study.py","scripts/r7_prune.py")]
    save(dest/"plan.json",dict(inputs={str(p):digest(p) for p in paths}, factors=FACTORS,
        exclude_fraction=.2,costs=[1,2],paths=20,holdout=False,deploy=False))
    sample = pd.read_parquet(checked(R3,"sample.parquet"))
    panel = pd.read_parquet(checked(MARKET,"market.parquet"))
    days = panel.index.unique("date")
    ends = days[~days.to_period("M").duplicated(keep="last")]
    warm = load_year(2019)
    warm = warm[warm.date.between("2019-08-01","2019-12-30")].copy()
    warm["tradable"] = ~warm.suspended
    cols = ["close","factor","tradable","amount","open","pre_close"]
    history = pd.concat([warm.set_index(["date","code"])[cols],panel[cols]])
    prices = (history.close*history.factor).where(history.tradable).unstack()
    if not prices.index.equals(load_indices()["000300"].loc["2019-08-01":days[-1]].index):
        raise ValueError("incomplete market calendar")
    gaps = (history.open/history.pre_close-1).where(history.tradable).unstack()
    raw = factors(sample,prices,history.amount.where(history.tradable).unstack(),gaps)
    del gaps
    del prices,history,warm
    ref = pd.read_parquet(checked(FIRST,"daily.parquet"))
    orders = pd.read_parquet(checked(FIRST,"orders.parquet"))
    monthly, books, logs, weights, rows, yearly = {}, {}, {}, [], [], []
    for band, active in ORIGINAL.items():
        if tuple(selected[band]["active"]) != active:
            raise ValueError("changed baseline")
        x = sample[sample.band.eq(band)]
        variants = plans(x,score(x,active),raw.loc[x.index])
        if set(variants)!={"base",*FACTORS}:
            raise ValueError("incomplete family")
        for model,plan in variants.items():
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
    summarize(books).to_csv(dest/"tail.csv",index=False)
    scored = sample[["date","code","band"]].join(raw)
    scored.groupby(["band","date"],observed=True)[list(FACTORS)].count().to_csv(dest/"coverage.csv")
    scored.to_parquet(dest/"features.parquet",index=False)
    pd.DataFrame(weights,columns=["band","model","date","code","weight"]).to_parquet(
        dest/"targets.parquet",index=False)
    pd.DataFrame(rows).to_csv(dest/"summary.csv",index=False)
    pd.concat(yearly).to_csv(dest/"annual.csv",index_label="year")
    m.to_csv(dest/"monthly.csv")
    for name,table in [("daily",books),("orders",logs)]:
        pd.concat(table,names=["strategy"]).reset_index(level=0).to_parquet(dest/(name+".parquet"))


if __name__=="__main__":
    with attempt(FIRST,"r19_risk") as folder:
        run(folder)
