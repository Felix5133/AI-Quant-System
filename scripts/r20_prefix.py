"""Recompute entry decisions with no market data beyond the end of 2022."""
from scripts.r20_entry import (SOURCE, R3, MARKET, BAND, ORIGINAL, MODELS, score,
                               prepare, solve, attempt, checked, digest, save)
from pathlib import Path
import pandas as pd


def check(root,dest):
    stop = pd.Timestamp("2022-12-30")
    x = pd.read_parquet(checked(R3,"sample.parquet")).reset_index(drop=True)
    x = x[x.band.eq(BAND)&x.date.le(stop)]
    raw = pd.read_parquet(checked(SOURCE,"features.parquet")).loc[x.index,["gap","downside"]]
    prepared,_ = prepare(x,score(x,ORIGINAL[BAND]),raw)
    panel = pd.read_parquet(checked(MARKET,"market.parquet")).loc[:stop]
    targets = pd.read_parquet(checked(root,"targets.parquet"))
    orders = pd.read_parquet(checked(root,"orders.parquet"))
    daily = pd.read_parquet(checked(root,"daily.parquet"))
    daily = daily[daily.index<=stop]
    results = {}
    for m in MODELS:
        if not m.startswith("entry_"):
            continue
        key = f"{BAND}/{m}/1"
        t,_,book,log,_ = solve(panel,prepared,m,1)
        z = targets[targets.strategy.eq(key)&targets.date.le(stop)]
        ref = {d:dict(zip(g.code,g.weight)) for d,g in z.groupby("date")}
        if t!=ref or len(t)!=37:
            raise ValueError("changed targets")
        pd.testing.assert_frame_equal(book,daily.loc[daily.strategy.eq(key),book.columns],
                                      check_freq=False,check_exact=True)
        old = orders.loc[orders.strategy.eq(key)&orders.date.le(stop),log.columns]
        pd.testing.assert_frame_equal(log,old.reset_index(drop=True),check_exact=True)
        results[key] = [len(t),len(book),len(log)]
    print(results)
    save(dest/"prefix.json",dict(results=results,source=digest(root/"complete.json"),
         script=digest(Path(__file__)),holdout=False,deploy=False))


if __name__=="__main__":
    root = Path("experiments/0dc5a404e0954c9ba701eedcb322efae")
    with attempt(root,"r20_prefix") as dest:
        check(root,dest)
