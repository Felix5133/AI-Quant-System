"""Post-hoc exposure diagnostics. No fitted parameter is used for trading."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.r4_attribution import outcomes, ROOT
from scripts.r24_style import R3, BAND, MODELS
from quant.workflow import attempt, checked
from quant.research import save, digest


def factors(pool):
    ratios = pd.DataFrame(dict(ep=pool.new_profit/pool.mv,bp=pool.new_book/pool.mv))
    g = ratios.groupby([pool.month,pool.sector])
    n = g.transform("size")
    style = g.rank().sub((n+1)/2,axis=0).div(n,axis=0).mean(axis=1)
    gross = style.abs().groupby(pool.month).transform("sum")
    if (gross<=0).any() or not np.isfinite(style).all():
        raise ValueError("degenerate spread")
    weights = 2*style/gross
    np.testing.assert_allclose(weights.groupby([pool.month,pool.sector]).sum(),0,atol=1e-12)
    return pd.DataFrame(dict(market=pool.groupby("month").gain.mean(),
                             value=(weights*pool.gain).groupby(pool.month).sum()))


def coefficients(data):
    x = np.column_stack([np.ones(len(data)),data.market,data.value])
    y = data.drop(columns=["market","value"])
    fit,_,rank,_ = np.linalg.lstsq(x,y.to_numpy(),rcond=None)
    if rank!=3 or not np.isfinite(fit).all():
        raise ValueError("invalid factor fit")
    return pd.Series(fit[2],index=y.columns)


def run(root,dest):
    x = pd.read_parquet(checked(R3,"sample.parquet"))
    pool,_ = outcomes(x[x.band.eq(BAND)])
    f = factors(pool[pool.month.dt.year.le(2025)])
    m = pd.read_csv(checked(root,"monthly.csv"),index_col=0,parse_dates=True)
    r = m.loc["2020":"2025",[f"{BAND}/{k}/1" for k in MODELS]]
    r.columns = list(MODELS)
    data = f.join(r,how="outer")
    if len(data)!=72 or data.isna().any().any():
        raise ValueError("incomplete monthly panel")
    beta = coefficients(data)
    idx = np.random.default_rng(2401).integers(72,size=(2000,18,1))
    idx = ((idx+np.arange(4))%72).reshape(2000,72)
    draws = pd.DataFrame([coefficients(data.iloc[i]) for i in idx])
    d = draws.sub(draws.v40,axis=0)
    table = pd.DataFrame(dict(beta=beta,delta=beta-beta.v40,lo=d.quantile(.025),hi=d.quantile(.975)))
    print(table.round(4))
    data.to_csv(dest/"returns.csv")
    table.to_csv(dest/"beta.csv",index_label="model")
    files = [r/"complete.json" for r in (ROOT,R3,root)]+[Path(__file__),Path("scripts/r4_attribution.py")]
    save(dest/"inputs.json",dict(inputs={str(p):digest(p) for p in files},holdout=False,deploy=False))


if __name__=="__main__":
    root = Path(sys.argv[1])
    with attempt(root,"r24_beta") as dest:
        run(root,dest)
