"""Extend the reviewed market history by two complete months, without overwriting it."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scripts import cn_daily,cn_extension,cn_financial,cn_window
from scripts.ashare_indices import load_indices
from scripts.cn_selection import attach,features,bucket
from quant.workflow import attempt,checked
from quant.research import save,digest

SOURCE = Path("experiments/65e1e35e1d1b4f3f8f51903af5e89736")
PREV = Path("experiments/5aba77bae92f4f3bba933c45bc89a2ac")
END = "2026-11-30"


def last_months(sessions):
    for name,sha in cn_daily.CHECKS.items():
        cn_daily.verify(cn_daily.ROOT/name,sha)
    raw = pq.ParquetFile(cn_daily.ROOT/"daily-complete.parquet")
    flags = cn_daily.valuation(False)
    parts=[]
    for i in range(raw.num_row_groups):
        a=raw.read_row_group(i,columns=["date","stock_code","open","close","amount","volume"])
        b=flags.read_row_group(i,columns=["date","stock_code","is_st"])
        if not a.select(["date","stock_code"]).equals(b.select(["date","stock_code"])):
            raise ValueError("misaligned ST flags")
        frame=a.append_column("is_st",b["is_st"]).to_pandas()
        parts.append(frame.loc[frame.date.between("2026-09-30",END)].copy())
    x=pd.concat(parts,ignore_index=True).rename(columns={"stock_code":"code"})
    x["date"]=x.date.astype("datetime64[ns]")
    x["st"]=pd.array(x.is_st,dtype="boolean").fillna(True).astype(bool)
    x["tradable"]=x.amount.gt(0)&x.volume.gt(0)
    act=pd.read_parquet(cn_daily.ROOT/"adj_factor.parquet").rename(columns={
        "stock_code":"code","ex_date":"date","back_factor":"factor"}).astype({"date":"datetime64[ns]"})
    x=pd.merge_asof(x.sort_values("date"),act.sort_values("date"),on="date",by="code")
    x["pre_close"]=(x.close*x.factor).groupby(x.code).shift()/x.factor
    x=x[x.date>="2026-10-01"].copy()
    roster=pd.read_parquet(cn_daily.ROOT/"stock_basic.parquet",
        columns=["stock_code","ipo_date","out_date"]).set_index("stock_code").apply(pd.to_datetime)
    x.loc[x.date.eq(x.code.map(roster.ipo_date))&x.factor.isna(),"factor"]=1.
    expected=sessions.searchsorted(roster.out_date.fillna(sessions[-1]+pd.Timedelta(days=1)))-sessions.searchsorted(roster.ipo_date)
    diff=expected-x.groupby("code").size().reindex(roster.index,fill_value=0)
    if diff.ne(0).any():
        raise ValueError(diff[diff.ne(0)].to_dict())
    if (not x.date.isin(sessions).all() or not x.code.isin(roster.index).all() or
        (x.date<x.code.map(roster.ipo_date)).any() or (x.date>=x.code.map(roster.out_date)).any()
        or not x[["close","open","factor"]].gt(0).all().all() or x.duplicated(["code","date"]).any()):
        raise ValueError("invalid new window")
    x[["open","close"]]=x[["open","close"]].round(2)
    x["delisted"]=False
    exits=roster.out_date[roster.out_date.between(sessions[0],sessions[-1])]
    gone=pd.DataFrame(dict(code=exits.index,date=sessions[sessions.searchsorted(exits)],
                           delisted=True,st=False,tradable=False))
    print("new window",len(sessions),len(x),x.code.nunique(),len(gone),flush=True)
    return pd.concat([x,gone],ignore_index=True).set_index(["date","code"]).sort_index()


def shares():
    raw=cn_financial.read_year("shares",2026,root=cn_extension.ROOT)
    names=cn_financial.REPORTS["shares"][2]
    x=raw.loc[raw.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)"),["SECUCODE",*names]].rename(columns=names)
    x["code"]=x.SECUCODE.str[:6]
    for key in ["notice_date","end_date"]:
        x[key]=pd.to_datetime(x[key]).dt.normalize()
    if not x.shares.gt(0).all() or x.notice_date.isna().any():
        raise ValueError("unverified shares")
    x["available_date"]=x[["notice_date","end_date"]].max(axis=1)
    return cn_financial._latest(pd.concat([cn_financial.load_shares(),x[x.available_date<=END]]),"end_date")


def prepare(root):
    calendar=load_indices()["000300"].loc["2019-12-31":END].index
    prior=cn_window.extend(pd.read_parquet(checked(SOURCE,"history.parquet")),calendar[calendar<"2026-10"])
    extra=last_months(calendar[calendar>="2026-10"])
    panel=pd.concat([prior,extra[prior.columns]])
    if not panel.index.is_unique or not panel.index.unique("date").equals(calendar):
        raise ValueError("invalid panel")
    signals=calendar[~calendar.to_period("M").duplicated(keep="last")][:-1]
    # Supply only the pre-window warm-up for early 2020.
    warm=cn_daily.load_year(2019)
    warm=warm[warm.date.between("2019-08-01","2019-12-30")].copy()
    warm["tradable"]=~warm.suspended
    columns=["close","factor","amount","tradable"]
    prices=pd.concat([warm.set_index(["date","code"])[columns],panel[columns]])
    active=prices.tradable
    feats=features((prices.close*prices.factor).where(active).unstack(),prices.amount.where(active).unstack(),signals)
    x=panel.loc[(signals,slice(None)),["close","tradable","st"]].join(feats).reset_index()
    x=attach(x,shares(),"end_date",["shares"])
    x["mv"]=x.shares*x.close
    x["band"]=bucket(x.mv)
    x=x[x.band.isin(["100-200","200-500"])&x.tradable&~x.st&x.vol.notna()&x.impact.notna()&x.adv.ge(1e7)].copy()
    old=pd.read_parquet(checked(PREV,"sample.parquet"))
    paired=old.merge(x,on=["date","code"],suffixes=("_old",""),validate="1:1")
    if len(paired)!=len(old):
        raise ValueError(("previous sample disagreement",len(paired),len(old)))
    np.testing.assert_allclose(paired.mv_old,paired.mv)
    panel.to_parquet(root/"market.parquet",compression="zstd")
    x.to_parquet(root/"liquid.parquet",index=False)
    save(root/"source.json",dict(history=digest(SOURCE/"complete.json"),code=digest(Path(__file__)),
        extension=digest(cn_extension.ROOT/"manifest.json"),months=len(signals),rows=len(panel)))
    print(len(signals),len(x),len(paired))


if __name__=="__main__":
    with attempt(SOURCE,"r3_market") as out:
        prepare(out)
