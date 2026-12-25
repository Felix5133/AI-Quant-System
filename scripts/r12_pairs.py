"""Post-hoc uncertainty in paired monthly log returns, never a selection gate."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.statistics import _bootstrap, hac_se
from quant.workflow import attempt, checked
from scripts.r12_stress import BAND, FIRST, ORIGINAL, TRIAL


def monthly(base, trial):
    expected = pd.period_range("2020-01", "2025-12", freq="M")
    if (not base.index.equals(trial.index) or not base.index.is_unique
            or not base.index.is_monotonic_increasing
            or not base.index.to_period("M").unique().equals(expected)):
        raise ValueError("misaligned paths")
    pair = pd.concat([base, trial], axis=1)
    if not np.isfinite(pair).all().all() or (pair <= -1).any().any():
        raise ValueError("invalid returns")
    delta = np.log1p(trial)-np.log1p(base)
    return delta.groupby(delta.index.to_period("M")).sum()


def run(first, second, dest):
    if first.resolve() == second.resolve() or digest(first/"complete.json") != digest(second/"complete.json"):
        raise ValueError("two matching runs required")
    for root in (first, second):
        checked(root, "stress_daily.parquet")
        checked(root, "summary.csv")
    source = pd.read_parquet(checked(FIRST, "daily.parquet"))
    key = BAND+"/"+ "+".join(ORIGINAL[BAND])
    summary = pd.read_csv(checked(first, "summary.csv")).set_index(["cost","model"])
    columns = {}
    for cost, path in [(1, checked(TRIAL,"daily.parquet")), (2, checked(first,"stress_daily.parquet"))]:
        base = source[source.strategy.eq(key+"/"+str(cost))].set_index("date")
        trial = pd.read_parquet(path)
        delta = monthly(base.returns.loc["2020":"2025"], trial.returns.loc["2020":"2025"])
        ratio = (1+summary.at[(cost,"trial"),"annual"])/(1+summary.at[(cost,"base"),"annual"])
        np.testing.assert_allclose(delta.sum()/6, np.log(ratio), rtol=0, atol=1e-12)
        columns[cost] = delta
    panel = pd.DataFrame(columns)
    panel.to_csv(dest/"monthly_log.csv")
    records = []
    for length in (3,6):
        bounds = _bootstrap(panel.to_numpy(), length, 10000, 1201)
        for cost, (lo, hi) in zip(panel, bounds):
            x = panel[cost].to_numpy()
            scale = 12*10000
            records.append(dict(cost=cost, months=length, annual_log_bp=x.mean()*scale,
                low_bp=lo*scale, high_bp=hi*scale, hac_se_bp=hac_se(x,length-1)*scale))
    table = pd.DataFrame(records)
    print(table.to_string(index=False))
    table.to_csv(dest/"intervals.csv", index=False)
    paths = [p/"complete.json" for p in (first,second,FIRST,TRIAL)]
    paths += [Path("scripts/r12_pairs.py"),Path("scripts/r12_stress.py"),Path("quant/statistics.py")]
    save(dest/"source.json", dict(deploy=False, holdout=False, exploratory=True, draws=10000,
         seed=1201, inputs={str(p):digest(p) for p in paths}))


if __name__ == "__main__":
    first, second = map(Path, sys.argv[1:])
    with attempt(first,"r12_pairs") as dest:
        run(first, second, dest)
