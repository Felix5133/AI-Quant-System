"""Third fixed family. Only dated public observations enter the scores."""
from pathlib import Path
from hashlib import sha256
import pandas as pd
import numpy as np
from scripts.cn_relative import BANDS, seats, trailing
from scripts.cn_selection import attach
from scripts.cn_quarter import load_quarter,load_seed
from scripts.cn_industry import load_industry
from scripts.cn_window import holdings, exposures
from scripts.r3_market import PREV
from scripts.r3_execution import replay
from quant.workflow import attempt,checked
from quant.research import save,digest
from quant.statistics import evaluate

ROOT=Path("experiments/b3ad47ee35ed4b6eb8759640ccc0af80")
RULES="legacy sector cash timely retain peer double triple thin delay lag large".split()


def exact(raw,slow):
    x=raw.copy()
    if (x.duplicated(["code","report_date"]).any() or not x.report_date.dt.is_quarter_end.all()
            or not (x.available_date>x.report_date).all()):
        raise ValueError("invalid vintage")
    q=x.report_date.dt.quarter
    if slow:
        cutoff=pd.to_datetime(dict(year=x.report_date.dt.year+1+q.eq(4).astype(int),
            month=q.map({1:4,2:8,3:10,4:5}),day=q.map({1:30,2:31,3:31,4:1})))
        x["available_date"]=x.available_date.where(x.available_date>=cutoff,cutoff)
    x["k"]=x.report_date.dt.year*4+q
    flows=x.set_index(["code","k"])[["cash","profit","available_date"]]
    z=x[q!=4].copy()
    z["fy"]=z.report_date.dt.year*4
    z["last"]=z.k-4
    for col in ["fy","last"]:
        z=z.join(flows.add_suffix("_"+col),on=["code",col],how="inner")
    for col in ["cash","profit"]:
        z[col]=z[col]+z[col+"_fy"]-z[col+"_last"]
    z["available_date"]=z[["available_date","available_date_fy","available_date_last"]].max(axis=1)
    return pd.concat([z,x[q==4]])[["code","report_date","available_date","profit","cash","book"]]


def industry(x,history,label):
    vintages=history[["available_date"]].drop_duplicates().sort_values("available_date")
    z=pd.merge_asof(x.sort_values("date"),vintages,left_on="date",right_on="available_date",
                    allow_exact_matches=False)
    return z.merge(history[["code","available_date","industry"]],how="left",
        on=["code","available_date"],validate="m:1").rename(columns={
        "industry":label,"available_date":label+"_known"})


def universe(raw,hist):
    x=pd.read_parquet(checked(ROOT,"liquid.parquet"))
    x=industry(industry(x,load_industry(),"sw"),hist,"sector")
    old=trailing(pd.concat([load_seed(),load_quarter()])).rename(columns={
        "q_profit":"profit","q_cash":"cash","q_book":"book","period_end":"report_date"})
    fresh=exact(raw,False)
    lag=fresh.assign(available_date=fresh.available_date+pd.Timedelta(days=31))
    x["valid"]=x.sw.notna()&x.sector.notna()
    for label,src in zip(["old","slow","new","lag"],[old,exact(raw,True),fresh,lag]):
        cols=["profit","cash","book"]
        x=attach(x,src,"report_date",cols)
        x["valid"] &= (x.date-x.report_date).dt.days.between(1,730)&x.book.gt(0)&np.isfinite(x[cols]).all(axis=1)
        x=x.rename(columns={k:label+"_"+k for k in cols+["report_date","report_date_known"]})
    return x


def rank_scores(x,b,version,group):
    def rank(v):
        return v.groupby([x.date,x[group]]).rank(pct=True)
    book=x[version+"_book"]
    earnings=x[version+"_profit"]
    quality=(rank(earnings/book)+rank((x[version+"_cash"]-earnings)/book))/2
    low=rank(-x.vol)
    liquid=(rank(x.adv)+rank(-x.impact))/2
    total=.8*low+.2*quality if b==BANDS[0] else (quality+low+liquid+rank(earnings/x.mv))/4
    return total,quality.groupby([x.date,x[group]]).rank(pct=True)


def choose(x,b,rule):
    group="sw" if rule=="legacy" else "sector"
    version=dict(legacy="old",sector="old",cash="slow",lag="lag").get(rule,"new")
    score,quality=rank_scores(x,b,version,group)
    if rule=="peer":
        score=x.code.map(lambda c:sha256(("cn-v1/"+c).encode()).hexdigest())
    ordered=x.assign(score=score,quality=quality).sort_values(["date","score","code"],ascending=[True,False,True])
    plan={}
    previous=set()
    for d,g in ordered.groupby("date"):
        weights={}
        quotas=seats(g.groupby(group).size())
        for name,z in g.groupby(group):
            n=quotas[name]
            ranked=z.code.tolist()
            keep=[c for c in ranked[:2*n] if c in previous]
            if rule in ("retain","lag"):
                keep.extend(c for c,q in zip(ranked[2*n:3*n],z.quality.iloc[2*n:3*n]) if c in previous and q>=.5)
            if rule=="peer":
                keep=[]
            picks=(keep+[c for c in ranked if c not in keep])[:n]
            weights.update(dict.fromkeys(picks,len(z)/len(g)/n))
        if max(weights.values())>.05000001 or not np.isclose(sum(weights.values()),1):
            raise ValueError("industry quota")
        plan[d]=weights
        previous=set(weights)
    return plan


def run(root):
    from scripts.r3_filings import load_filings
    from scripts.r3_sector import load_sector
    hist=load_sector()
    modules = ("r3_study r3_execution r3_filings r3_sector r3_market cn_selection cn_relative "
               "cn_execution cn_industry cn_window cn_quarter cn_financial cn_extension cn_st")
    save(root/"plan.json",dict(paths=24,live=False,holdout=False,rules=RULES,
        inputs={p.as_posix():digest(p) for p in [
        *(Path("scripts")/(m+".py") for m in modules.split()),
        *Path("data/ashare").glob("*/manifest.json"),Path("docs/SPEC/CN_ROUND3.md"),
        ROOT/"complete.json", PREV/"complete.json"]}))
    x=universe(load_filings(),hist)
    x.groupby(["date","band"],observed=True).valid.agg(["sum","size"]).to_csv(root/"coverage.csv")
    x=x[x.valid].copy()
    if not x.filter(regex="_known$").lt(x.date,axis=0).all().all():
        raise ValueError("input not available before signal")
    x.to_parquet(root/"sample.parquet",index=False)
    membership=x[["date","sector_known"]].drop_duplicates().merge(
        hist.rename(columns={"available_date":"sector_known"}),on="sector_known",how="left")
    gaps=[]
    panel=pd.read_parquet(checked(ROOT,"market.parquet"))
    days=panel.index.unique("date")
    ends=days[~days.to_period("M").duplicated(keep="last")]
    levels=(panel.close*panel.factor).where(panel.tradable).mask(panel.delisted,0).unstack().ffill(limit=60).loc[ends]
    fwd=(levels.shift(-1).fillna(0)/levels.where(levels>0)-1).iloc[:-1].stack(future_stack=True)
    pools=x.join(fwd.rename("gain"),on=["date","code"])
    if not np.isfinite(pools.gain).all():
        raise ValueError("bad benchmark")
    stats,logs,paths,decisions,monthly,tests=[],{},{},[],{},{}
    for b in BANDS:
        sample=x[x.band.eq(b)]
        monthly[b+"/pool"]=pools[pools.band.eq(b)].groupby("date").gain.mean().loc[ends[:-1]].to_numpy()
        for rule in RULES:
            key=b+"/"+rule
            if rule in ["legacy","sector","cash","timely","retain","peer","lag"]:
                plan=choose(sample,b,rule)
            else:
                plan=base
            if rule=="retain":
                base=plan
            if rule=="delay":
                plan={days[days.get_loc(d)+1]:w for d,w in plan.items()}
            if len(plan)!=83:
                raise ValueError("incomplete dates")
            decisions.extend((key,d,c,w) for d,grp in plan.items() for c,w in grp.items())
            ledger,orders=replay(panel,plan,capital=1e7 if rule=="large" else 1e6,
                cost={"double":2,"triple":3}.get(rule,1),participation=.0002 if rule=="thin" else .001)
            if (orders.signal_date>=orders.date).any() or (ledger.cash<0).any():
                raise ValueError("execution audit")
            actual=holdings(panel,ledger,orders)
            if rule not in ("legacy","delay"):
                drift=exposures(key,membership,sample.rename(columns={"sector":"industry"}),
                                plan,actual,ledger)
                if any(row[-1]>1e-9 for row in drift if row[3]=="target"):
                    raise ValueError("sector weights do not match eligible universe")
                gaps.extend(drift)
            np.testing.assert_allclose(ledger.costs.sum(),orders.costs.sum())
            paths[key]=ledger
            logs[key]=orders
            monthly[key]=ledger.equity.loc[ends].pct_change().iloc[1:].to_numpy()
            for phase,a,z in [("history","2020","2025"),("seen","2026-01","2026-09"),("new","2026-10","2026-11")]:
                part=ledger.loc[a:z]
                w=(1+part.returns).cumprod()
                stats.append(dict(band=b,rule=rule,phase=phase,net=w.iloc[-1]-1,
                    annual=w.iloc[-1]**(1/6)-1 if phase=="history" else np.nan,
                    drawdown=(w/w.cummax().clip(lower=1)-1).min(),turnover=part.turnover.sum(),
                    fees=part.costs.sum(),cash=(part.cash/part.equity).mean(),names=part.positions.mean()))
            print(key,flush=True)
        for lhs,rhs in [("sector","legacy"),("cash","sector"),("timely","cash"),
                        ("retain","timely"),("retain","peer"),("retain","pool")]:
            tests[b+"/"+lhs+"-"+rhs]=(monthly[b+"/"+lhs]-monthly[b+"/"+rhs])[:72]
    result=evaluate(pd.DataFrame(tests).to_numpy())
    result.update(names=list(tests),means=[v.mean() for v in tests.values()])
    save(root/"statistics.json",result)
    pd.DataFrame(gaps,columns=["strategy","signal","first_close","stage","groups",
        "max_gap","total_gap"]).to_csv(root/"exposure.csv",index=False)
    pd.DataFrame(monthly,index=ends[1:]).to_csv(root/"monthly.csv")
    pd.DataFrame(stats).to_csv(root/"summary.csv",index=False)
    pd.DataFrame(decisions,columns=["strategy","date","code","weight"]).to_parquet(root/"targets.parquet",index=False)
    for name,data in [("orders",logs),("daily",paths)]:
        pd.concat(data,names=["strategy"]).reset_index().to_parquet(root/(name+".parquet"),index=False)


if __name__=="__main__":
    with attempt(ROOT,"cn_third_fixed") as dest:
        run(dest)
