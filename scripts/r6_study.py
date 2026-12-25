"""Frozen, offline comparison of additions and removals on the R3 universe."""
from pathlib import Path
import numpy as np
import pandas as pd

from quant.workflow import attempt, checked
from quant.research import digest, save
from quant.statistics import evaluate
from scripts.ashare_indices import load_indices
from scripts.cn_relative import seats
from scripts.cn_study import metrics
from scripts.cn_window import holdings
from scripts.r3_execution import replay
from scripts.r3_study import rank_scores
from scripts.r4_attribution import BANDS, ROOT, RUN
from scripts.r6_growth import growth
from scripts.r6_momentum import momentum

MODELS = ["original", *"ABCDEF"]
EXTRA = ["growth","momentum","dividend"]


def pct(x, values):
    if np.isinf(values).any():
        raise ValueError("infinite input")
    groups = values.groupby([x.date,x.sector])
    count = groups.transform("count")
    # The average of ranks 1/n ... n/n. An entirely absent group gets a constant.
    mean = ((count+1)/(2*count.where(count>0))).fillna(.5)
    return groups.rank(pct=True).fillna(mean)


def scores(x,b):
    low = pct(x,-x.vol)
    value = pct(x,x.new_profit/x.mv)
    quality = (pct(x,x.new_profit/x.new_book)+pct(x,(x.new_cash-x.new_profit)/x.new_book))/2
    out = dict(original=rank_scores(x,b,"new","sector")[0], A=low,
               B=(low+value)/2, C=(quality+low+value)/3)
    for name,field in zip("DEF",EXTRA):
        out[name] = (low+value+pct(x,x[field]))/3
    return pd.DataFrame(out,index=x.index)


def plans(x, sc):
    """Identical two-seat-multiple retention and industry quotas for every model."""
    if not x.index.equals(sc.index) or not np.isfinite(sc).all().all():
        raise ValueError("incomplete scores")
    result = {key:{} for key in sc}
    previous = {key:set() for key in sc}
    for day,g in x[["date","code","sector"]].join(sc).groupby("date"):
        quota = seats(g.groupby("sector").size())
        for key in sc:
            weights = {}
            ordered = g.sort_values([key,"code"],ascending=[False,True])
            for sector,grp in ordered.groupby("sector"):
                n = quota[sector]
                names = grp.code.tolist()
                keep = [c for c in names[:2*n] if c in previous[key]]
                picks = (keep+[c for c in names if c not in keep])[:n]
                weights.update(dict.fromkeys(picks,len(names)/len(g)/n))
            if max(weights.values())>.050000001 or abs(sum(weights.values())-1)>1e-10:
                raise ValueError("invalid weights")
            previous[key] = set(weights)
            result[key][day] = weights
    return result


def run(dest):
    from scripts.r6_dividend import dividend
    modules = ("r6_study r6_growth r6_momentum r6_dividend r3_study r3_execution r3_filings "
               "r4_attribution cn_window cn_relative cn_study cn_execution cn_daily ashare_indices cn_financial cn_extension")
    paths = [ROOT/"complete.json",RUN/"complete.json",Path("docs/SPEC/CN_ROUND6.md"),
             *(Path("scripts")/(m+".py") for m in modules.split()),
             *Path("data/ashare").glob("*/manifest.json")]
    save(dest/"plan.json",dict(inputs={p.as_posix():digest(p) for p in paths},
         models=MODELS,costs=[1,2],paths=28,holdout=False,deploy=False))
    sample = pd.read_parquet(checked(RUN,"sample.parquet"))
    for field,fn in zip(EXTRA,[growth,momentum,dividend]):
        x = fn(sample)
        if not sample.index.equals(x.index) or x.isna().all():
            raise ValueError("missing feature "+field)
        sample[field] = x
    sample[["date","code","band",*EXTRA]].to_parquet(dest/"features.parquet",index=False)
    sample.groupby(["band","date"],observed=True)[EXTRA].agg(["count","size"]).to_csv(dest/"coverage.csv")
    original = pd.read_parquet(checked(RUN,"daily.parquet"))
    panel = pd.read_parquet(checked(ROOT,"market.parquet"))
    days = panel.index.unique("date")
    ends = days[~days.to_period("M").duplicated(keep="last")]
    benchmark = load_indices()["000300"].close.loc[ends].pct_change().loc["2020":"2025"]
    tables,orders,targets,monthly,stats = {},{},[],{},[]
    for b in BANDS:
        x = sample[sample.band==b]
        family = plans(x,scores(x,b))
        for model,plan in family.items():
            if not pd.DatetimeIndex(plan).equals(ends[:-1]):
                raise ValueError("incomplete signals")
            targets.extend((b,model,d,c,w) for d,v in plan.items() for c,w in v.items())
            for cost in (1,2):
                key = f"{b}/{model}/{cost}"
                book,log = replay(panel,plan,cost=cost)
                holdings(panel,book,log)
                if model=="original" and cost==1:
                    ref = original[original.strategy.eq(b+"/timely")].set_index("date")
                    pd.testing.assert_frame_equal(book,ref[book.columns],check_exact=True,check_freq=False)
                tables[key],orders[key] = book,log
                monthly[key] = book.equity.loc[ends].pct_change().iloc[1:]
                hist = book.loc["2020":"2025"]
                row = metrics(hist,log.set_index("date").loc["2020":"2025"],benchmark)
                recent = book.loc["2026"].equity/book.loc["2025"].equity.iloc[-1]
                stats.append(dict(strategy=key,band=b,model=model,cost=cost,**row,
                    ytd=recent.iloc[-1]-1,ytd_dd=(recent/recent.cummax().clip(lower=1)-1).min()))
                print(key,flush=True)
    m = pd.DataFrame(monthly)
    m.to_csv(dest/"monthly.csv")
    diffs = pd.DataFrame({b+"/"+k:m[b+"/"+k+"/1"]-m[b+"/original/1"]
                          for b in BANDS for k in MODELS[1:]}).loc["2020":"2025"]
    result = evaluate(diffs.to_numpy())
    result.update(names=list(diffs),means=diffs.mean().tolist())
    save(dest/"statistics.json",result)
    pd.DataFrame(stats).to_csv(dest/"summary.csv",index=False)
    pd.DataFrame(targets,columns=["band","model","date","code","weight"]).to_parquet(
        dest/"targets.parquet",index=False)
    pd.concat(tables,names=["strategy"]).reset_index().to_parquet(dest/"daily.parquet",index=False)
    pd.concat(orders,names=["strategy"]).reset_index(level=0).to_parquet(dest/"orders.parquet",index=False)


if __name__=="__main__":
    with attempt(RUN,"cn_r6_fixed") as folder:
        run(folder)
