"""Compare actual and intended style concentrations using the same valuation scale."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import checked, attempt
from quant.statistics import evaluate
from scripts.r24_style import BAND, MODELS, R3
from scripts.r7_prune import LOSS, TURNOVER_INCREASE


def eligible(t):
    b = t.loc["v40"]
    return ((t.annual>=b.annual-LOSS["annual"]) & (t.stress>=b.stress-LOSS["stress"])
            & (t.sharpe>=b.sharpe-LOSS["sharpe"]) & (t.drawdown>=b.drawdown-LOSS["drawdown"])
            & (t.turnover<=b.turnover*(1+TURNOVER_INCREASE))
            & t.value.lt(b.value) & t.double_top.lt(b.double_top)
            & t.target_value.lt(b.target_value) & t.target_top.lt(b.target_top))


def targets(x,weights):
    z = x[["date","code","sector"]].assign(ep=x.new_profit/x.mv,bp=x.new_book/x.mv)
    groups = z.groupby(["date","sector"])[["ep","bp"]]
    n = groups.transform("size")
    ranks = groups.rank().sub((n+1)/2,axis=0).div(n,axis=0)
    values = z[["date","code"]].assign(value=ranks.mean(axis=1),top=ranks.gt(.25).all(axis=1))
    t = weights.merge(values,on=["date","code"],how="left",validate="m:1")
    if t.isna().any().any() or t.duplicated(["strategy","date","code"]).any():
        raise ValueError("invalid target match")
    t["target_value"] = t.value*t.weight
    t["target_top"] = t.top*t.weight
    sums = t.groupby(["strategy","date"])[["target_value","target_top","weight"]].sum()
    np.testing.assert_allclose(sums.weight,1,atol=1e-12,rtol=0)
    return sums.reset_index().rename(columns={"date":"signal_date"})


def run(src,dest):
    x = pd.read_parquet(checked(R3,"sample.parquet"))
    target = targets(x[x.band.eq(BAND)],pd.read_parquet(checked(src,"targets.parquet")))
    a = pd.read_csv(checked(src,"style.csv"),parse_dates=["date","signal_date"])
    z = a.merge(target,on=["strategy","signal_date"],how="outer",validate="1:1")
    if z.isna().any().any() or len(z)!=12*83 or not z.coverage.between(0,1+1e-12).all():
        raise ValueError("invalid monthly coverage")
    z["model"] = z.strategy.str.split("/").str[1]
    z = z[z.date.dt.year.between(2020,2025)&z.strategy.str.endswith("/1")].copy()
    # Bound the effect of unmatched positions by the full centered rank range.
    z["lower"] = z.value*z.coverage - .5*(1-z.coverage)
    z["upper"] = z.value*z.coverage + .5*(1-z.coverage)
    z["joint_upper"] = z.double_top*z.coverage+(1-z.coverage)
    z["joint_lower"] = z.double_top*z.coverage
    z.to_csv(dest/"monthly_style.csv",index=False)
    s = pd.read_csv(checked(src,"summary.csv"),index_col=0)
    k = [f"{BAND}/{m}/1" for m in MODELS]
    t = s.loc[k].copy()
    t.index = list(MODELS)
    t["stress"] = s.loc[[v[:-1]+"2" for v in k],"annual"].values
    t = t.join(z.groupby("model").mean(numeric_only=True))
    t["coverage_min"] = z.groupby("model").coverage.min()
    t["eligible"] = eligible(t)
    matrix = z.pivot(index="date",columns="model",values="value")
    diff = matrix[list(MODELS[1:])].sub(matrix.v40,axis=0)
    if diff.shape!=(72,5):
        raise ValueError("incomplete contrasts")
    stats = evaluate(diff.to_numpy())
    stats.update(names=list(diff),means=diff.mean().tolist())
    save(dest/"exposure_stats.json",stats)
    t.to_csv(dest/"comparison.csv",index_label="model")
    print(t[["annual","stress","drawdown","value","double_top","target_value","target_top","eligible"]].round(5))
    options = t[t.eligible]
    choice = options.value.idxmin() if len(options) else "v40"
    print("research choice",choice)
    files = [src/"complete.json",R3/"complete.json",Path(__file__),Path("scripts/r7_prune.py"),
             Path("quant/statistics.py")]
    save(dest/"review.json",dict(choice=choice,deploy=False,holdout=False,
                                  inputs={str(f):digest(f) for f in files}))


if __name__=="__main__":
    root = Path(sys.argv[1])
    with attempt(root,"r24_review") as folder:
        run(root,folder)
