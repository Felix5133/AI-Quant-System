"""Offline, industry retention buffers without changing the frozen execution engine."""
from pathlib import Path
import pandas as pd

from quant.workflow import attempt, checked
from quant.research import digest, save
from quant.statistics import evaluate
from scripts.r7_prune import R3, MARKET, ORIGINAL, score, replay, historical
from scripts.r19_tail import _es
from scripts.r20_plans import prepare
from scripts.r22_plan import plan
from scripts.r20_positions import held
from scripts.r22_pairs import compare

SOURCE = Path("experiments/9ac6c2a23d9c497596083b2d98e9cec8")
BAND = "200-500"
REF = Path("experiments/0dc5a404e0954c9ba701eedcb322efae")
MODELS = ("base1","base2","base3","gap1","gap2","gap3")


def solve(panel, prepared, model, cost):
    # Each pass settles at least one more month. A signal cannot affect its own close.
    targets = plan(prepared,model,{})
    for step in range(1,len(prepared)+2):
        book, orders = replay(panel,targets,cost=cost)
        actual = held(panel,book,orders)
        if not targets.keys() <= actual.keys():
            raise ValueError("missing signal inventory")
        revised = plan(prepared,model,actual)
        if revised == targets:
            return targets,actual,book,orders,step
        targets = revised
    raise ValueError("unsettled targets")


def run(dest):
    paths = [r/"complete.json" for r in (REF,SOURCE,R3,MARKET)]
    paths += [Path("scripts")/(m+".py") for m in
              "r22_buffer r20_positions r20_plans r22_plan r22_pairs r3_execution cn_execution cn_relative r7_prune r19_tail".split()]
    paths.extend(map(Path,["docs/SPEC/CN_ROUND22.md","quant/statistics.py"]))
    save(dest/"plan.json",dict(inputs={str(p):digest(p) for p in paths},models=MODELS,
         band=BAND,costs=[1,2],holdout=False,deploy=False))
    sample = pd.read_parquet(checked(R3,"sample.parquet")).reset_index(drop=True)
    raw = pd.read_parquet(checked(SOURCE,"features.parquet"))
    pd.testing.assert_frame_equal(sample[["date","code","band"]],raw[["date","code","band"]])
    x = sample[sample.band.eq(BAND)]
    prepared,flags = prepare(x,score(x,ORIGINAL[BAND]),raw.loc[x.index,["gap","downside"]])
    x[["date","code","sector"]].join(flags).to_parquet(dest/"flags.parquet",index=False)
    panel = pd.read_parquet(checked(MARKET,"market.parquet"))
    days = panel.index.unique("date")
    ends = days[~days.to_period("M").duplicated(keep="last")]
    if len(prepared)!=83 or not pd.DatetimeIndex(prepared).equals(ends[:-1]):
        raise ValueError("incomplete calendar")
    old = pd.read_parquet(checked(REF,"daily.parquet"))
    logs = pd.read_parquet(checked(REF,"orders.parquet"))
    books,orders,monthly = {},{},{}
    positions,weights,rows,years = [],[],[],[]
    for model in MODELS:
        for cost in (1,2):
            key = f"{BAND}/{model}/{cost}"
            targets,actual,book,log,steps = solve(panel,prepared,model,cost)
            if model in ("base2","gap2"):
                prior = "entry_gap" if model=="gap2" else "base"
                original = f"{BAND}/{prior}/{cost}"
                ref = old[old.strategy.eq(original)]
                pd.testing.assert_frame_equal(book,ref[book.columns],check_exact=True,check_freq=False)
                pd.testing.assert_frame_equal(log,logs.loc[logs.strategy.eq(original),log.columns].reset_index(drop=True),
                                              check_exact=True)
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
    pairs = compare(books)
    pairs.to_csv(dest/"pairs.csv",index=False)
    m = pd.DataFrame(monthly)
    diff = pd.DataFrame({f"{l}-{r}":m[f"{BAND}/{l}/1"]-m[f"{BAND}/{r}/1"]
                         for l,r in pairs.loc[pairs.cost.eq(1),["left","right"]].values}).loc["2020":"2025"]
    if diff.shape!=(72,7):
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
    with attempt(REF,"r22_buffer") as dest:
        run(dest)
