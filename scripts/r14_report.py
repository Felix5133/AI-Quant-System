"""Descriptive funding and paired-return diagnostics for a verified R14 run."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.statistics import _bootstrap
from quant.workflow import attempt, checked
from scripts.r12_pairs import monthly


def run(source, audit, dest):
    import json

    inputs = json.loads(checked(audit,"source.json").read_bytes())["inputs"]
    if inputs.get(str(source/"complete.json")) != digest(source/"complete.json"):
        raise ValueError("audit does not cover this run")
    funding = pd.read_csv(checked(source,"funding.csv"))
    cover = pd.read_csv(checked(source,"coverage.csv"))
    audit_cover = pd.read_csv(checked(audit,"monthly.csv"))
    pd.testing.assert_frame_equal(cover, audit_cover, check_exact=True)
    daily = pd.read_parquet(checked(source,"daily.parquet"))
    stats, cash = [], []
    for cost in (1,2):
        returns = daily[daily.cost.eq(cost)].pivot(index="date",columns="model",values="returns")
        delta = monthly(returns.base.iloc[1:],returns.topup.iloc[1:]).to_numpy()
        lo,hi = _bootstrap(delta[:,None],3,10000,1401)[0]*120000
        stats.append(dict(cost=cost,annual_log_bp=delta.mean()*120000,low_bp=lo,high_bp=hi))
        for model in ("base","topup"):
            first = funding[funding.cost.eq(cost) & funding.model.eq(model) & funding.session.eq(1)]
            out = cover[cover.cost.eq(cost) & cover.model.eq(model)]
            if len(first)!=72 or first.signal.tolist()!=out.signal_date.tolist():
                raise ValueError("signal mismatch")
            for label,rows in [("initial",slice(0,1)),("later",slice(1,None)),("all",slice(None))]:
                x = first.iloc[rows]
                fields = ["prior_cash","free","sale_net","rejected","released","other","closing"]
                means = x[fields].div(x.nav,axis=0).mean()
                np.testing.assert_allclose(means.iloc[1:6].sum(),means.closing,rtol=0,atol=1e-12)
                cash.append(dict(cost=cost,model=model,window=label,**means.to_dict(),
                    sale_fraction=x.sale_net.sum()/x.closing.sum(),
                    **out.iloc[rows][["covered1","covered2"]].mean().to_dict()))
    pd.DataFrame(cash).to_csv(dest/"cash.csv",index=False)
    pd.DataFrame(stats).to_csv(dest/"intervals.csv",index=False)
    print(pd.DataFrame(stats).to_string(index=False))
    paths = [source/"complete.json",audit/"complete.json",Path("scripts/r14_report.py"),
             Path("scripts/r12_pairs.py"),Path("quant/statistics.py")]
    save(dest/"source.json",dict(deploy=False,holdout=False,exploratory=True,seed=1401,
        draws=10000,block_months=3,inputs={str(p):digest(p) for p in paths}))


if __name__ == "__main__":
    source,audit = map(Path,sys.argv[1:])
    with attempt(source,"r14_report") as folder:
        run(source,audit,folder)
