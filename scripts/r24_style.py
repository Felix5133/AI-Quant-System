"""Fixed-budget valuation allocation on the frozen A-share research universe."""
from pathlib import Path
import pandas as pd

from quant.workflow import attempt, checked
from quant.research import digest, save
from quant.statistics import evaluate
from scripts.r7_prune import R3, MARKET, historical
from scripts.r19_tail import _es, summarize
from scripts.r20_plans import prepare
from scripts.r22_buffer import BAND, SOURCE, solve
from scripts.r24_weights import scores
from scripts.r24_exposure import exposure

REF = Path("experiments/bdab5a0bbbe74114abf7d7536b5a7bf8")
MODELS = ("v40","v30","v25","v20","ep15","bp15")
PAIRS = [(m,"v40") for m in MODELS[1:]]


def compare(books):
    rows = []
    for cost in (1,2):
        for left,right in PAIRS:
            a,b = (books[f"{BAND}/{m}/{cost}"] for m in (left,right))
            delta = summarize({f"{BAND}/base/{cost}":b,f"{BAND}/{left}/{cost}":a}).iloc[1]
            rows.append(dict(cost=cost,left=left,right=right,es_delta=delta.es_delta,
                             lo=delta.lo,hi=delta.hi))
    return pd.DataFrame(rows)


def run(dest):
    paths = [r/"complete.json" for r in (REF,SOURCE,R3,MARKET)]
    paths += [Path("scripts")/(m+".py") for m in
              "r24_style r24_weights r24_exposure cn_window r6_study cn_book_price r22_buffer r20_positions r20_plans r22_plan r3_execution cn_execution cn_relative r7_prune r19_tail".split()]
    paths.extend(map(Path,["docs/SPEC/CN_ROUND24.md","quant/statistics.py"]))
    save(dest/"plan.json",dict(inputs={str(p):digest(p) for p in paths},models=MODELS,
         band=BAND,costs=[1,2],holdout=False,deploy=False))
    sample = pd.read_parquet(checked(R3,"sample.parquet")).reset_index(drop=True)
    raw = pd.read_parquet(checked(SOURCE,"features.parquet"))
    pd.testing.assert_frame_equal(sample[["date","code","band"]],raw[["date","code","band"]])
    x = sample[sample.band.eq(BAND)]
    ranks = scores(x)
    if set(ranks.columns)!=set(MODELS) or not ranks.index.equals(x.index):
        raise ValueError("invalid allocation family")
    risk = raw.loc[x.index,["gap","downside"]]
    x[["date","code","sector"]].join(ranks).to_parquet(dest/"scores.parquet",index=False)
    panel = pd.read_parquet(checked(MARKET,"market.parquet"))
    days = panel.index.unique("date")
    ends = days[~days.to_period("M").duplicated(keep="last")]
    old = pd.read_parquet(checked(REF,"daily.parquet"))
    logs = pd.read_parquet(checked(REF,"orders.parquet"))
    styles = []
    books,orders,monthly = {},{},{}
    positions,weights,rows,years = [],[],[],[]
    for model in MODELS:
        prepared,flags = prepare(x,ranks[model],risk)
        if len(prepared)!=83 or not pd.DatetimeIndex(prepared).equals(ends[:-1]):
            raise ValueError("incomplete calendar")
        if model=="v40":
            x[["date","code","sector"]].join(flags).to_parquet(dest/"flags.parquet",index=False)
        for cost in (1,2):
            key = f"{BAND}/{model}/{cost}"
            targets,actual,book,log,steps = solve(panel,prepared,"gap2",cost)
            if model=="v40":
                original = f"{BAND}/book_gap2/{cost}"
                ref = old[old.strategy.eq(original)]
                pd.testing.assert_frame_equal(book,ref[book.columns],check_exact=True,check_freq=False)
                pd.testing.assert_frame_equal(log,logs.loc[logs.strategy.eq(original),log.columns].reset_index(drop=True),
                                              check_exact=True)
            style = exposure(panel,book,log,x)
            if not pd.DatetimeIndex(style.signal_date).equals(ends[:-1]):
                raise ValueError("misaligned exposure")
            styles.append(style.assign(strategy=key))
            positions.extend((key,d,c) for d in targets for c in sorted(actual[d]))
            weights.extend((key,d,c,w) for d,g in targets.items() for c,w in g.items())
            books[key],orders[key] = book,log
            monthly[key] = book.equity.loc[ends].pct_change(fill_method=None).iloc[1:]
            rows.append(dict(strategy=key,passes=steps,**historical(book),
                es05=_es(book.loc["2020":"2025","returns"].to_numpy()),
                exposure=(1-book.cash/book.equity).loc["2020":"2025"].mean(),
                seen_2026=book.equity.iloc[-1]/book.loc["2025"].equity.iloc[-1]-1))
            for year,g in book.loc["2020":"2025"].groupby(lambda d:d.year):
                nav = (1+g.returns).cumprod()
                years.append(dict(strategy=key,year=year,turnover=g.turnover.sum(),fees=g.costs.sum(),net=nav.iloc[-1]-1,es=_es(g.returns.to_numpy()),
                    drawdown=(nav/nav.cummax().clip(lower=1)-1).min()))
            print(key,steps,flush=True)
    pd.concat(styles,ignore_index=True).to_csv(dest/"style.csv",index=False)
    pairs = compare(books)
    pairs.to_csv(dest/"pairs.csv",index=False)
    m = pd.DataFrame(monthly)
    diff = pd.DataFrame({f"{l}-{r}":m[f"{BAND}/{l}/1"]-m[f"{BAND}/{r}/1"]
                         for l,r in pairs.loc[pairs.cost.eq(1),["left","right"]].values}).loc["2020":"2025"]
    if diff.shape!=(72,5):
        raise ValueError("incomplete comparisons")
    stats = evaluate(diff.to_numpy())
    stats.update(names=list(diff),means=diff.mean().tolist())
    save(dest/"statistics.json",stats)
    m.to_csv(dest/"monthly.csv")
    pd.DataFrame(rows).to_csv(dest/"summary.csv",index=False)
    pd.DataFrame(years).to_csv(dest/"years.csv",index=False)
    pd.DataFrame(positions,columns=["strategy","date","code"]).to_parquet(dest/"held.parquet",index=False)
    pd.DataFrame(weights,columns=["strategy","date","code","weight"]).to_parquet(dest/"targets.parquet",index=False)
    for name,table in [("daily",books),("orders",orders)]:
        pd.concat(table,names=["strategy"]).reset_index(level=0).to_parquet(dest/(name+".parquet"))


if __name__=="__main__":
    with attempt(REF,"r24_style") as dest:
        run(dest)
