"""Post-run peak, trough and recovery diagnostics on the six research years."""
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked


def episode(nav):
    if (not nav.index.is_monotonic_increasing or not nav.index.is_unique
            or not np.isfinite(nav).all() or not nav.gt(0).all()):
        raise ValueError("invalid equity path")
    dd = nav/nav.cummax()-1
    trough = dd.idxmin()
    if dd.loc[trough]>=0:
        raise ValueError("no drawdown")
    high = nav.loc[:trough].max()
    peak = nav.loc[:trough][lambda s:s.eq(high)].index[-1]
    later = nav.loc[trough:]
    recovered = later[later>=high]
    recovery = recovered.index[0] if len(recovered) else pd.NaT
    return dict(peak=peak,trough=trough,recovery=recovery,drawdown=dd.loc[trough],
                sessions_to_trough=len(nav.loc[peak:trough])-1,
                sessions_to_recover=len(nav.loc[trough:recovery])-1 if len(recovered) else None)


def run(src,dest):
    d = pd.read_parquet(checked(src,"daily.parquet"))
    stats = pd.read_csv(checked(src,"summary.csv"),index_col="strategy")
    rows = []
    for key,g in d.groupby("strategy"):
        nav = g.equity.loc["2019-12-31":"2025-12-31"]
        if nav.iloc[0]!=1_000_000:
            raise ValueError("missing initial capital")
        row = episode(nav)
        np.testing.assert_allclose(row["drawdown"],stats.at[key,"drawdown"],rtol=0,atol=1e-12)
        rows.append(dict(strategy=key,**row))
    table = pd.DataFrame(rows)
    table.to_csv(dest/"episodes.csv",index=False)
    print(table[table.strategy.str.contains("gap[123]/1")].to_string(index=False))
    save(dest/"inputs.json",dict(source=digest(src/"complete.json"),script=digest(Path(__file__)),
         deploy=False,holdout=False))


if __name__=="__main__":
    src = Path("experiments/14afba9022eb42e99a34add1837b4ca6")
    with attempt(src,"r22_drawdown") as dest:
        run(src,dest)
