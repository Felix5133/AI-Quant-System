"""Frozen R20 references and counterfactuals with equal industry exclusion counts."""
from pathlib import Path
import pandas as pd
from quant.workflow import attempt, checked
from quant.research import digest, save
from quant.statistics import evaluate
from scripts.r20_entry import BAND, SOURCE, MARKET, R3, ORIGINAL, historical, score, held, replay
from scripts.r19_tail import summarize, _es
from scripts.r21_rank import prepare, plan
from scripts.r21_check import check

REF = Path("experiments/0dc5a404e0954c9ba701eedcb322efae")
MODELS = ("low_gap","low_both","high_gap","high_both")


def match(panel,prepared,model,cost,budget):
    targets,_ = plan(prepared,model,{},budget)
    for step in range(1,len(targets)+2):
        book,orders = replay(panel,targets,cost=cost)
        actual = held(panel,book,orders)
        if not targets.keys() <= actual.keys():
            raise ValueError("missing inventory")
        revised,blocked = plan(prepared,model,actual,budget)
        if revised==targets:
            return targets,blocked,actual,book,orders,step
        targets = revised
    raise ValueError("unsettled targets")


def run(dest):
    paths = [root/"complete.json" for root in (REF,SOURCE,R3,MARKET)]
    paths += [Path("scripts")/(m+".py") for m in
        "r21_match r21_rank r21_check r20_plans r20_positions r20_entry r19_tail r7_prune r3_execution cn_relative cn_execution".split()]
    paths.extend(map(Path,["docs/SPEC/CN_ROUND21.md","quant/statistics.py"]))
    save(dest/"plan.json",dict(inputs={str(p):digest(p) for p in paths},models=MODELS,
          band=BAND,costs=[1,2],holdout=False,deploy=False))
    def prior(name):
        return pd.read_parquet(checked(REF,name+".parquet"))
    flags,old,logs,weights = map(prior,["flags","daily","orders","targets"])
    x = pd.read_parquet(checked(R3,"sample.parquet")).reset_index(drop=True)
    x = x[x.band.eq(BAND)]
    raw = pd.read_parquet(checked(SOURCE,"features.parquet")).loc[x.index]
    pd.testing.assert_frame_equal(x[["date","code"]],raw[["date","code"]])
    pd.testing.assert_frame_equal(x[["date","code","sector"]].reset_index(drop=True),flags[["date","code","sector"]])
    risk = raw[["gap","downside"]]
    prepared = prepare(x,score(x,ORIGINAL[BAND]),risk)
    panel = pd.read_parquet(checked(MARKET,"market.parquet"))
    days = panel.index.unique("date")
    ends = days[~days.to_period("M").duplicated(keep="last")]
    if len(prepared)!=83 or not pd.DatetimeIndex(prepared).equals(ends[:-1]):
        raise ValueError("wrong calendar")
    books,orders,monthly = {},{},{}
    targets,excluded,rows,years,tails = [],[],[],[],[]
    for level,anchor,test in [("low","gap","both"),("high","both","gap")]:
        for cost in (1,2):
            ref = f"{BAND}/entry_{anchor}/{cost}"
            t = {d:dict(zip(g.code,g.weight)) for d,g in weights[weights.strategy.eq(ref)].groupby("date")}
            b,o = replay(panel,t,cost=cost)
            pd.testing.assert_frame_equal(b,old.loc[old.strategy.eq(ref),b.columns],check_exact=True,check_freq=False)
            pd.testing.assert_frame_equal(o,logs.loc[logs.strategy.eq(ref),o.columns].reset_index(drop=True),check_exact=True)
            h = held(panel,b,o)
            hit = flags.gap if anchor=="gap" else flags.gap|flags.downside
            blocked = hit & pd.Series([c not in h[d] for d,c in zip(flags.date,flags.code)])
            budget = blocked.groupby([flags.date,flags.sector]).sum().to_dict()
            exclude = {d:set(g.code[blocked.loc[g.index]]) for d,g in flags.groupby("date")}
            candidate = match(panel,prepared,test,cost,budget)
            check(x,risk,candidate[2],budget,test,candidate[0],candidate[1])
            for model,(tar,exc,actual,book,log,steps) in [(anchor,(t,exclude,h,b,o,1)),(test,candidate)]:
                key = f"{BAND}/{level}_{model}/{cost}"
                if any(exc[d] & (actual[d]|set(tar[d])) for d in tar):
                    raise ValueError("wrong exemption")
                excluded.extend((key,d,c) for d in tar for c in sorted(exc[d]))
                targets.extend((key,d,c,w) for d,g in tar.items() for c,w in g.items())
                books[key],orders[key] = book,log
                monthly[key] = book.equity.loc[ends].pct_change(fill_method=None).iloc[1:]
                rows.append(dict(strategy=key,passes=steps,**historical(book),
                     seen_2026=book.equity.iloc[-1]/book.loc["2025"].equity.iloc[-1]-1))
                for year,g in book.loc["2020":"2025"].groupby(lambda d:d.year):
                    nav = (1+g.returns).cumprod()
                    years.append(dict(strategy=key,year=year,net=nav.iloc[-1]-1,es=_es(g.returns.to_numpy()),
                        drawdown=(nav/nav.cummax().clip(lower=1)-1).min()))
                print(key,steps,flush=True)
            keys = [f"{BAND}/{level}_{m}/{cost}" for m in ("gap","both")]
            paired = summarize({f"{BAND}/base/{cost}":books[keys[0]],keys[1]:books[keys[1]]})
            paired["strategy"] = keys
            tails.append(paired)
    m = pd.DataFrame(monthly)
    diff = pd.DataFrame({l:m[f"{BAND}/{l}_both/1"]-m[f"{BAND}/{l}_gap/1"]
                         for l in ("low","high")}).loc["2020":"2025"]
    if diff.shape!=(72,2):
        raise ValueError("wrong family")
    stats = evaluate(diff.to_numpy())
    stats.update(names=list(diff),means=diff.mean().tolist())
    save(dest/"statistics.json",stats)
    m.to_csv(dest/"monthly.csv")
    pd.DataFrame(rows).merge(pd.concat(tails),on="strategy",validate="1:1").to_csv(dest/"summary.csv",index=False)
    pd.DataFrame(years).to_csv(dest/"years.csv",index=False)
    pd.DataFrame(excluded,columns=["strategy","date","code"]).to_parquet(dest/"excluded.parquet",index=False)
    pd.DataFrame(targets,columns=["strategy","date","code","weight"]).to_parquet(dest/"targets.parquet",index=False)
    for name,table in [("daily",books),("orders",orders)]:
        pd.concat(table,names=["strategy"]).reset_index(level=0).to_parquet(dest/(name+".parquet"))


if __name__=="__main__":
    with attempt(REF,"r21_match") as dest:
        run(dest)
