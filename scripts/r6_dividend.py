"""Trailing gross dividends on ex-date, from historical Eastmoney implementation notices."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd

from scripts.cn_financial import API, read_page, urlencode
from scripts import cn_daily
from quant.research import digest, save

ROOT = Path("data/ashare/r6_dividend")
START, STOP = "2018-11-01", "2026-11-01"
FIELDS = "SECUCODE,NOTICE_DATE,EX_DIVIDEND_DATE,REPORT_DATE,ASSIGN_PROGRESS,PRETAX_BONUS_RMB,BONUS_IT_RATIO,BONUS_RATIO,IT_RATIO"


def year_data(year,fetch=False):
    lo,hi = max(START,f"{year}-01-01"),min(STOP,f"{year+1}-01-01")
    def get(page):
        endpoint = API+"?"+urlencode(dict(reportName="RPT_SHAREBONUS_DET",columns=FIELDS,
            filter=f"(EX_DIVIDEND_DATE>='{lo}')(EX_DIVIDEND_DATE<'{hi}')",
            sortColumns="EX_DIVIDEND_DATE,SECURITY_CODE,REPORT_DATE",sortTypes="1,1,1",
            source="WEB",client="WEB",pageSize=500,pageNumber=page))
        return read_page(ROOT/f"{year}-{page:03}.json",endpoint,fetch)
    batch=get(1)
    rows=list(batch["data"])
    for page in range(2,batch["pages"]+1):
        more=get(page)
        if (more["count"],more["pages"])!=(batch["count"],batch["pages"]):
            raise ValueError("page drift")
        rows.extend(more["data"])
    data=pd.DataFrame(rows)
    if (len(data)!=batch["count"] or data.duplicated(["SECUCODE","EX_DIVIDEND_DATE","REPORT_DATE"]).any()
            or not data.EX_DIVIDEND_DATE.between(lo,hi,inclusive="left").all()):
        raise ValueError(f"bad dividend archive {year}")
    return data


def raw(fetch=False):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return pd.concat(pool.map(lambda year:year_data(year,fetch),range(2018,2027)),ignore_index=True)


def events(frame):
    z=frame.loc[frame.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)")].copy()
    z["code"]=z.SECUCODE.str[:6]
    z["ex"]=pd.to_datetime(z.EX_DIVIDEND_DATE).dt.normalize()
    z["notice"]=pd.to_datetime(z.NOTICE_DATE).dt.normalize()
    z["period"]=pd.to_datetime(z.REPORT_DATE).dt.normalize()
    z["bonus"]=z.BONUS_IT_RATIO.fillna(0.)/10
    z["cash"]=z.PRETAX_BONUS_RMB.fillna(0.)/10
    if (z.empty or not z.ASSIGN_PROGRESS.eq("实施分配").all()
            or z[["ex","notice","period"]].isna().any().any()
            or z.duplicated(["code","period"]).any() or (z.period>z.ex).any()
            or not np.isfinite(z[["bonus","cash"]]).all().all()
            or (z[["bonus","cash"]]<0).any().any() or (z.bonus+z.cash<=0).any()
            or not np.allclose(z.bonus*10,z.BONUS_RATIO.fillna(0)+z.IT_RATIO.fillna(0))
            or (z.duplicated(["code","ex"],keep=False)&z.bonus.gt(0)).any()):
        raise ValueError("invalid or ambiguous implemented distributions")
    return z[["code","ex","notice","bonus","cash"]]


def archive(fetch=False):
    roster=cn_daily.ROOT/"stock_basic.parquet"
    cn_daily.verify(roster,cn_daily.CHECKS[roster.name])
    frame=raw(fetch)
    z=events(frame)
    index=ROOT/"manifest.json"
    meta=dict(start=START,stop_exclusive=STOP,rows=len(frame),eligible=len(z),
              roster=digest(roster),files={p.name:digest(p) for p in sorted(ROOT.glob("20*.json"))})
    if fetch and not index.exists():
        with index.open("x",encoding="utf8") as f:
            json.dump(meta,f,indent=2,sort_keys=True)
    if json.loads(index.read_bytes())!=meta:
        raise ValueError("dividend archive changed")
    stocks=pd.read_parquet(roster,columns=["stock_code","ipo_date"]).set_index("stock_code")
    return z,pd.to_datetime(stocks.ipo_date)


def trailing(sample,z,ipo):
    """Trailing 365 days, gross CNY per post-bonus share / unadjusted signal close."""
    x=sample[["date","code","close"]].reset_index(drop=True)
    if (x[["date","code"]].isna().any().any() or not np.isfinite(x.close).all()
            or not x.close.gt(0).all() or x.duplicated(["date","code"]).any()):
        raise ValueError("invalid dividend sample")
    x["start"]=x.date-pd.Timedelta(days=365)
    valid=(x.date.lt(STOP)&x.start.ge(START)&x.start.ge(x.code.map(ipo)))
    all_rows=x.assign(row=x.index).merge(z,on="code",how="inner")
    known=all_rows[all_rows.notice.lt(all_rows.date)]
    # Signal-day distributions do not enter the numerator. A known split
    # effective today still changes the share units of all earlier dividends.
    window=known[known.ex.between(known.start,known.date)].sort_values(["row","ex"],ascending=False)
    scale=(1+window.bonus).groupby(window.row).cumprod()
    paid=window.cash.where(window.ex.lt(window.date),0.)/scale
    totals=paid.groupby(window.row).sum().reindex(x.index,fill_value=0.)
    return (totals/x.close).where(valid).set_axis(sample.index).rename("dividend")


def dividend(sample):
    """Assume no distribution if no event after a full year of listing and coverage."""
    return trailing(sample,*archive())


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    z,ipo=archive(parser.parse_args().fetch)
    print("Eligible events, codes, cash, no-cash bonus",len(z),z.code.nunique(),
          z.cash.gt(0).sum(),z.cash.eq(0).sum())
