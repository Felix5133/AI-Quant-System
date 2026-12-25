"""One-pass backward elimination for the two frozen research baselines."""
from pathlib import Path
import numpy as np
import pandas as pd
from quant.workflow import attempt,checked
from quant.research import digest,save
from scripts.r3_execution import replay
from scripts.cn_window import holdings
from scripts.r6_study import plans

R3=Path("experiments/adaf5b549c3947e9bd0c888be0e2427c")
MARKET=Path("experiments/b3ad47ee35ed4b6eb8759640ccc0af80")
IC=Path("experiments/41b0019e21324f788d30c588d9a77fd1")
R6=Path("experiments/d27eeb2a33574cfe93d76dc07463b223")
ORIGINAL={"100-200":("low_vol","quality"),"200-500":("quality","low_vol","liquidity","value")}
IC_LIMIT=.03
LOSS={"annual":.005,"stress":.005,"sharpe":.05,"drawdown":.02}
TURNOVER_INCREASE=.10


def score(x,active):
    """Compute only selected raw inputs. Share group construction across ranks."""
    raw={}
    if "quality" in active:
        raw["profit"]=x.new_profit/x.new_book
        raw["cash"]=(x.new_cash-x.new_profit)/x.new_book
    if "low_vol" in active:
        raw["low_vol"]=-x.vol
    if "liquidity" in active:
        raw["volume"]=x.adv
        raw["impact"]=-x.impact
    if "value" in active:
        raw["value"]=x.new_profit/x.mv
    if not active or len(set(active))!=len(active) or not set(active)<=set(ORIGINAL["200-500"]):
        raise ValueError("invalid factor list")
    data=pd.DataFrame(raw,index=x.index)
    if not np.isfinite(data).all().all():
        raise ValueError("invalid factor data")
    r=data.groupby([x.date,x.sector],sort=False).rank(pct=True)
    if "quality" in active:
        r["quality"]=(r.profit+r.cash)/2
    if "liquidity" in active:
        r["liquidity"]=(r.volume+r.impact)/2
    if tuple(active)==ORIGINAL["100-200"] and x.band.eq("100-200").all():
        return .8*r.low_vol+.2*r.quality
    return sum(r[k] for k in active)/len(active)


def weak(means,active):
    if not all(np.isfinite(means[k]) for k in active):
        raise ValueError("missing IC")
    return sorted((k for k in active if means[k]<IC_LIMIT),key=means.get)


def failures(candidate,ref):
    if not all(np.isfinite(row[k]) for row in (candidate,ref) for k in (*LOSS,"turnover")):
        raise ValueError("invalid performance")
    rejected=[k for k,tolerance in LOSS.items() if candidate[k]<ref[k]-tolerance-1e-12]
    if candidate["turnover"]>ref["turnover"]*(1+TURNOVER_INCREASE)+1e-12:
        rejected.append("turnover")
    return rejected


def reduce_once(band,means,evaluate):
    active=ORIGINAL[band]
    baseline=current=evaluate(active)
    rows=[dict(removed="none",active="+".join(active),accepted=True,failures="",**current)]
    for factor in weak(means,active):
        if len(active)==1:
            break
        subset=tuple(k for k in active if k!=factor)
        trial=evaluate(subset)
        reasons=sorted(set(failures(trial,current)+failures(trial,baseline)))
        rows.append(dict(removed=factor,active="+".join(subset),accepted=not reasons,
                         failures=",".join(reasons),**trial))
        if not reasons:
            active,current=subset,trial
    return active,rows


def historical(book):
    x=book.loc["2020":"2025"]
    return dict(annual=(x.equity.iloc[-1]/1e6)**(1/6)-1,
        sharpe=x.returns.mean()/x.returns.std()*np.sqrt(len(x)/6),
        drawdown=x.drawdown.min(),turnover=x.turnover.sum()/6,fees=x.costs.sum())


def run(dest):
    inputs=[p/"complete.json" for p in (R3,MARKET,IC,R6)]
    inputs+=[Path("scripts")/(k+".py") for k in
             ("r7_prune","r6_study","r3_execution","cn_execution","cn_relative","cn_window")]
    inputs.append(Path("docs/SPEC/CN_ROUND7.md"))
    save(dest/"plan.json",dict(inputs={p.as_posix():digest(p) for p in inputs},
        original=ORIGINAL,ic_limit=IC_LIMIT,loss=LOSS,turnover_increase=TURNOVER_INCREASE,
        deploy=False,holdout=False))
    ic=pd.read_csv(checked(IC,"ic.csv"),parse_dates=["month"])
    x=pd.read_parquet(checked(R3,"sample.parquet"))
    panel=pd.read_parquet(checked(MARKET,"market.parquet"))
    ref=pd.read_parquet(checked(R6,"daily.parquet"))
    days=panel.index.unique("date")
    ends=days[~days.to_period("M").duplicated(keep="last")]
    results,ledgers,logs,selected,targets=[],{},{},{},[]
    for band,initial in ORIGINAL.items():
        sample=x[x.band.eq(band)]
        hist=ic[ic.band.eq(band)&ic.month.dt.year.between(2020,2025)]
        if not hist.month.tolist()==ends[1:73].tolist() or hist[list(initial)].isna().any().any():
            raise ValueError("incomplete diagnostic")
        means=hist[list(initial)].mean().to_dict()
        def evaluate(active):
            name=band+"/"+("+".join(active))
            signal=score(sample,active)
            weights=plans(sample,signal.to_frame("score"))["score"]
            if not pd.DatetimeIndex(weights).equals(ends[:-1]):
                raise ValueError("signal date mismatch")
            targets.extend((name,d,c,w) for d,g in weights.items() for c,w in g.items())
            match={("low_vol",):"A",("quality","low_vol","value"):"C",
                   ("low_vol","value"):"B",initial:"original"}.get(active)
            for cost in (1,2):
                key=name+"/"+str(cost)
                book,orders=replay(panel,weights,cost=cost)
                holdings(panel,book,orders)
                if match:
                    prior=ref[ref.strategy.eq(f"{band}/{match}/{cost}")].set_index("date")
                    pd.testing.assert_frame_equal(book,prior[book.columns],check_exact=True,check_freq=False)
                ledgers[key],logs[key]=book,orders
            result=historical(ledgers[name+"/1"])
            result["stress"]=historical(ledgers[name+"/2"])["annual"]
            print(name,flush=True)
            return result
        factors,rows=reduce_once(band,means,evaluate)
        selected[band]=dict(active=factors,means=means)
        for step,row in enumerate(rows):
            book=ledgers[band+"/"+row["active"]+"/1"]
            results.append(dict(band=band,step=step,**row,
                seen_2026=book.equity.iloc[-1]/book.loc["2025"].equity.iloc[-1]-1))
    save(dest/"selection.json",dict(bands=selected,deploy=False))
    pd.DataFrame(results).to_csv(dest/"decisions.csv",index=False)
    pd.DataFrame(targets,columns=["model","date","code","weight"]).to_parquet(dest/"targets.parquet",index=False)
    pd.concat(ledgers,names=["strategy"]).reset_index().to_parquet(dest/"daily.parquet",index=False)
    pd.concat(logs,names=["strategy"]).reset_index(level=0).to_parquet(dest/"orders.parquet",index=False)


if __name__=="__main__":
    with attempt(R6,"r7_prune") as out:
        run(out)
