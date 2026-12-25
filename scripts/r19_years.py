"""Post-run diagnostics only. No parameter selection."""
from pathlib import Path
import pandas as pd
from quant.workflow import checked, attempt
from quant.research import digest, save
from scripts.r19_tail import _es


def run(src, dest):
    daily = pd.read_parquet(checked(src,"daily.parquet")).sort_index()
    targets = pd.read_parquet(checked(src,"targets.parquet"))
    targets = targets[targets.date.between("2019-12-31","2025-11-30")]
    targets = targets.pivot(index=["band","date","code"],columns="model",values="weight").fillna(0)
    rows = []
    for key, book in daily.loc["2020":"2025"].groupby("strategy"):
        band,model,cost = key.split("/")
        w = targets.loc[band]
        changes = (w[model]-w.base).abs().groupby(level="date").sum()/2
        assert len(changes)==72
        for year,x in book.groupby(book.index.year):
            nav = (1+x.returns).cumprod()
            dd = nav/nav.cummax().clip(lower=1)-1
            signal_year = (changes.index.to_period("M")+1).year
            rows.append(dict(strategy=key,year=year,es=_es(x.returns.to_numpy()),
                annual_dd=dd.min(),trough=dd.idxmin(),net=nav.iloc[-1]-1,
                reallocated=changes[signal_year==year].mean()))
    table = pd.DataFrame(rows)
    assert len(table)==120 and not table.isna().any().any()
    table.to_csv(dest/"years.csv",index=False)
    files = [src/"complete.json",Path(__file__),Path("scripts/r19_tail.py")]
    save(dest/"source.json",dict(holdout=False,deploy=False,inputs={str(p):digest(p) for p in files}))


if __name__=="__main__":
    src = Path("experiments/9ac6c2a23d9c497596083b2d98e9cec8")
    with attempt(src,"r19_years") as dest:
        run(src,dest)
