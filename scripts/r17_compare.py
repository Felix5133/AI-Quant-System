"""Post-replay quality diagnostics only. External PB values never enter scores."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts import cn_daily, cn_cap_check
from scripts.r17_book import score, pct, ORIGINAL


def key_check():
    path = cn_daily.ROOT/"daily-complete.parquet"
    cn_daily.verify(path,cn_daily.CHECKS[path.name])
    quotes, prices = cn_daily.valuation(False),pq.ParquetFile(path)
    if quotes.num_row_groups != prices.num_row_groups:
        raise ValueError("row group mismatch")
    for i in range(quotes.num_row_groups):
        cols = ["stock_code","date"]
        if not quotes.read_row_group(i,columns=cols).equals(prices.read_row_group(i,columns=cols)):
            raise ValueError("quote identifiers changed")
    print(quotes.num_row_groups,"key blocks verified")


def compare(z,ref,label):
    x = z.merge(ref[["date","code","pb"]],on=["date","code"],how="left",validate="1:1")
    rows = []
    for day,g in x.groupby("date"):
        part = g[g.pb.gt(0)&np.isfinite(g.pb)]
        peers = part[part.groupby("sector").code.transform("size").gt(1)]
        def center(series):
            group = series.groupby(peers.sector)
            count = group.transform("size")
            return (group.rank()-(count+1)/2)/count
        reference = center(1/peers.pb)
        for field in ["new_book","single","valid"]:
            bp = part[field]/part.mv
            error = (bp*part.pb-1).abs()
            corr = bp.rank().corr((1/part.pb).rank()) if len(part)>1 else np.nan
            ranked = center(peers[field]/peers.mv)
            scale = np.sqrt((ranked@ranked)*(reference@reference))
            rows.append(dict(source=label,date=day,model=field,n=len(g),observed=len(part),
                rank_corr=corr,median_abs_relative=error.median(),over_25=int((error>.25).sum()),
                peers=len(peers),sector_corr=(ranked@reference)/scale if scale else np.nan))
    return pd.DataFrame(rows)


def run(a,b,archive,dest):
    if a.resolve()==b.resolve() or digest(a/"complete.json")!=digest(b/"complete.json"):
        raise ValueError("replications required")
    for folder in (a,b):
        for name in ["signals.parquet","changes.csv","summary.csv","annual.csv"]:
            checked(folder,name)
    z = pd.read_parquet(checked(a,"signals.parquet"))
    base = score(z,ORIGINAL["200-500"])
    detail = z[["date","code","sector","single_used"]].copy()
    for field in ["new_book","single"]:
        ranks = pct(z,z[field]/z.mv)
        detail[field+"_rank"] = ranks
        detail[field+"_score"] = (4*base+ranks)/5
    detail[detail.date.between("2022-07-01","2022-08-31") & detail.sector.eq("B")].to_csv(
        dest/"sector_B.csv",index=False)
    key_check()
    daily = pd.read_parquet(checked(archive,"reference.parquet"),
        filters=[("date","in",z.date.unique().tolist())]).rename(columns={"pb_mrq":"pb"})
    cn_cap_check.load_check()
    year = z[z.date.dt.month.eq(12)]
    files = [cn_cap_check.ROOT/(d.strftime("%Y%m%d")+".parquet") for d in sorted(year.date.unique())]
    annual = pd.concat([pd.read_parquet(p,columns=["symbol","time","pb"]) for p in files])
    annual = annual.assign(code=annual.symbol.str[:6]).rename(columns={"time":"date"})
    results = pd.concat([compare(z,daily,"daily"),compare(year,annual,"year_end")])
    results.to_csv(dest/"comparison.csv",index=False)
    print(results.groupby(["source","model"]).agg(n=("n","sum"),observed=("observed","sum"),
        sessions=("rank_corr","count"),rho=("rank_corr","mean"),sector_rho=("sector_corr","mean"),
        median_error=("median_abs_relative","median"),over_25=("over_25","sum")).to_string())
    paths = [p/"complete.json" for p in (a,b,archive)]
    paths += [Path("scripts/r17_compare.py"),cn_cap_check.ROOT/"manifest.json",cn_daily.ROOT/"manifest.json"]
    save(dest/"source.json",dict(inputs={str(p):digest(p) for p in paths},
        diagnostic_only=True,deploy=False,holdout=False))


if __name__=="__main__":
    a,b,archive = map(Path,sys.argv[1:])
    with attempt(a,"r17_compare") as folder:
        run(a,b,archive,folder)
