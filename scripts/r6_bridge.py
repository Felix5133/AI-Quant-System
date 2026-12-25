"""Link the difference between two existing books without fitting another strategy."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from quant.research import digest,save
from quant.workflow import checked,attempt
from scripts.r4_attribution import RUN,ROOT,outcomes,linking


def bridge(a,b):
    if not a.index.equals(b.index) or not np.isfinite([a.values,b.values]).all():
        raise ValueError("missing paired data")
    factor=linking(a.net,b.net)
    selection=a.target-b.target
    fees=b.fee-a.fee
    execution=(a.net+a.fee-a.target)-(b.net+b.fee-b.target)
    result=pd.DataFrame(dict(selection=selection,execution=execution,fees=fees)).mul(factor,axis=0)
    net=(1+a.net).prod()-(1+b.net).prod()
    np.testing.assert_allclose(result.sum().sum(),net,rtol=0,atol=1e-12)
    return result


def run(source,dest):
    save(dest/"inputs.json",{p.as_posix():digest(p) for p in [source/"complete.json",
        ROOT/"complete.json",RUN/"complete.json",Path("scripts/r4_attribution.py"),Path(__file__)]})
    x,_=outcomes(pd.read_parquet(checked(RUN,"sample.parquet")))
    cols=["band","date","code"]
    targets=pd.read_parquet(checked(source,"targets.parquet")).merge(
        x[cols+["month","gain"]],on=cols,how="left",validate="m:1")
    if targets.gain.isna().any():
        raise ValueError("missing target return")
    gains=(targets.weight*targets.gain).groupby(
        [targets.band.astype(str)+"/"+targets.model+"/1",targets.month]).sum()
    monthly=pd.read_csv(checked(source,"monthly.csv"),index_col=0,parse_dates=True)
    daily=pd.read_parquet(checked(source,"daily.parquet"))
    books={}
    for key,g in daily[daily.strategy.str.endswith("/1")].groupby("strategy"):
        grouped=g.groupby(g.date.dt.to_period("M"))
        fee=(grouped.costs.sum()/grouped.equity.last().shift()).iloc[1:]
        if not monthly.index.to_period("M").equals(fee.index):
            raise ValueError("invalid fee dates")
        books[key]=pd.DataFrame(dict(net=monthly[key],target=gains.loc[key],fee=fee.to_numpy()))
    rows=[]
    for key,book in books.items():
        band,model,_=key.split("/")
        if model=="original":
            continue
        for base in (["original","B"] if model in ("C","D","E","F") else ["original"]):
            ref=books[f"{band}/{base}/1"]
            for start,end in [("2020","2025"),("2026","2026")]:
                a,b=book.loc[start:end],ref.loc[start:end]
                parts=bridge(a,b).sum()
                rows.append(dict(band=band,model=model,base=base,start=start,
                                 net_gap=parts.sum(),**parts.to_dict()))
    result=pd.DataFrame(rows)
    result.to_csv(dest/"bridge.csv",index=False)
    print(result[(result.band=="200-500")&result.model.isin(["C","E","F"])].round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    src=parser.parse_args().source
    with attempt(src,"cn_r6_bridge") as out:
        run(src,out)
