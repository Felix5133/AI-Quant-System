"""Public market inputs for Jan-Sep 2026. No signals or orders."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts import cn_daily, cn_financial, cn_st
from scripts.ashare_indices import load_indices


ROOT = Path("data/ashare/extension")
START, END = "2026-01-01", "2026-09-30"
# Issuers absent from every session of this raw snapshot, though still listed.
GAPS = ("002231", "300344", "300379", "300391", "600355", "603056", "605081")


def supplement():
    cn_daily.verify(cn_st.WHEEL, cn_st.SHA)
    sys.path.insert(0, str(cn_st.WHEEL))
    import baostock as bs
    socket.setdefaulttimeout(15)
    for attempt in range(4):
        if bs.login().error_code != "0":
            raise RuntimeError("anonymous public data unavailable")
        try:
            for code in GAPS:
                path = ROOT / (code+".csv")
                if path.exists():
                    continue
                symbol = ("sh." if code.startswith("6") else "sz.") + code
                time.sleep(.4)
                response = bs.query_history_k_data_plus(symbol, cn_st.FIELDS, start_date="2025-12-01",
                    end_date=END, frequency="d", adjustflag="3")
                if response.error_code != "0":
                    raise RuntimeError((symbol, response.error_code))
                frame = response.get_data()
                if (response.error_code != "0" or list(frame) != cn_st.FIELDS.split(",")
                        or frame.empty or not frame.code.eq(symbol).all()):
                    raise ValueError(f"invalid data {symbol}")
                frame.to_csv(path, mode="x", index=False)
                print(symbol, len(frame), flush=True)
            return
        except RuntimeError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
        finally:
            bs.logout()


def _source():
    for name, expected in cn_daily.CHECKS.items():
        cn_daily.verify(cn_daily.ROOT / name, expected)
    raw = pq.ParquetFile(cn_daily.ROOT / "daily-complete.parquet")
    flags = cn_daily.valuation(False)
    result = []
    for i in range(raw.num_row_groups):
        a = raw.read_row_group(i, columns=["date","stock_code","open","close","amount","volume"])
        b = flags.read_row_group(i, columns=["date","stock_code","is_st"])
        if not a.select(["date","stock_code"]).equals(b.select(["date","stock_code"])):
            raise ValueError("ST dates or tickers do not match")
        local = a.append_column("is_st", b["is_st"]).to_pandas()
        result.append(local[local.date.between("2025-12-01", END)].copy())
    q = pd.concat(result, ignore_index=True).rename(columns={"stock_code":"code"})
    q["suspended"] = ~(q.volume.gt(0) & q.amount.gt(0))
    q["is_st"] = pd.array(q.is_st, dtype="boolean").fillna(True).astype(bool)
    q["amount"] = q.amount.where(~q.suspended, 0.)
    return q.drop(columns="volume")


def _missing():
    frames = []
    for code in GAPS:
        df = pd.read_csv(ROOT / (code+".csv"), parse_dates=["date"])
        symbol = ("sh." if code.startswith("6") else "sz.") + code
        if (list(df) != cn_st.FIELDS.split(",") or not df.code.eq(symbol).all()
                or not df.isST.isin([0,1]).all() or not df.tradestatus.isin([0,1]).all()
                or not df.date.between("2025-12-01",END).all()):
            raise ValueError("unexpected supplemental quote")
        # Recheck the two independent downloads against the prior overlap window.
        old = pd.read_csv(cn_st.ROOT / (code+".csv"), parse_dates=["date"])
        pd.testing.assert_frame_equal(df[df.date<START].reset_index(drop=True),
            old[old.date>="2025-12-01"].reset_index(drop=True), check_exact=True, check_dtype=False)
        df["code"] = code
        df["is_st"] = df.pop("isST").astype(bool)
        df["suspended"] = df.pop("tradestatus").eq(0)
        df["amount"] = df.amount.where(~df.suspended, 0.)
        frames.append(df.drop(columns="preclose"))
    return pd.concat(frames, ignore_index=True)


def _align(prices, listing, actions, sessions):
    if (prices.duplicated(["code","date"]).any() or not prices.code.isin(listing.index).all()
            or prices[["code","date","is_st","suspended"]].isna().any().any()
            or actions.duplicated(["code","date"]).any()):
        raise ValueError("invalid quote or action keys")
    actions = actions.astype({"date":"datetime64[ns]"})
    prices = prices.astype({"date":"datetime64[ns]"})
    x = pd.merge_asof(prices.sort_values("date"), actions.sort_values("date"), by="code", on="date")
    x = x.join(listing, on="code", validate="m:1")
    # IPO starts at unit adjustment if not seeded yet (688808). Never backfill a later event.
    x.loc[x.date.eq(x.ipo_date) & x.factor.isna(), "factor"] = 1.
    x[["open","close"]] = x[["open","close"]].round(2)
    x["pre_close"] = (x.close*x.factor).groupby(x.code).shift()/x.factor
    x = x[x.date.between(START,END)].copy()
    if (not pd.DatetimeIndex(x.date.unique()).equals(sessions) or
            (x.date < x.ipo_date).any() or (x.date >= x.out_date).any()):
        raise ValueError("invalid session or listing bounds")
    # Every listed session must be accounted for, including explicit halts.
    expected = (sessions.searchsorted(listing.out_date.fillna(sessions[-1]+pd.Timedelta(days=1)))
                - sessions.searchsorted(listing.ipo_date))
    if not np.array_equal(x.groupby("code").size().reindex(listing.index,fill_value=0),expected):
        raise ValueError("missing active ticker sessions")
    if (not np.isfinite(x[["open","close","amount","factor"]]).all().all()
            or not x[["open","close","factor"]].gt(0).all().all()
            or not x.amount.gt(0).eq(~x.suspended).all()
            or not x.loc[x.date>x.ipo_date,"pre_close"].gt(0).all()):
        raise ValueError("unusable prices, adjustments or turnover")
    order = ["date","code","open","close","amount","is_st","factor","ipo_date","out_date",
             "suspended","pre_close"]
    return x[order].sort_values(["date","code"]).reset_index(drop=True)


def _shares():
    raw = cn_financial.read_year("shares",2026,root=ROOT)
    fields = cn_financial.REPORTS["shares"][2]
    q = raw.loc[raw.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)"),
                ["SECUCODE", *fields]].rename(columns={"SECUCODE":"symbol", **fields})
    for name in ["notice_date","end_date"]:
        q[name] = pd.to_datetime(q[name]).dt.normalize()
    if (not q.end_date.dt.year.eq(2026).all() or q.notice_date.isna().any()
            or not q.shares.gt(0).all() or (q.a_shares>q.shares).any()):
        raise ValueError("invalid historical shares")
    q["available_date"] = q[["end_date","notice_date"]].max(axis=1)
    q = q[q.available_date<=END].drop(columns="is_use")
    return q.assign(code=q.symbol.str[:6],source="shares")


def prepare(fetch=False):
    if fetch:
        ROOT.mkdir(parents=True,exist_ok=True)
        cn_financial.read_year("shares",2026,fetch=True,root=ROOT)
        supplement()
    primary = _source()
    instruments = pd.read_parquet(cn_daily.ROOT / "stock_basic.parquet",
        columns=["stock_code","ipo_date","out_date"]).set_index("stock_code").apply(pd.to_datetime)
    actions = pd.read_parquet(cn_daily.ROOT / "adj_factor.parquet").rename(columns={
        "stock_code":"code","ex_date":"date","back_factor":"factor"})
    calendar = load_indices()["000300"].loc[START:END].index
    extra = _align(pd.concat([primary,_missing()],ignore_index=True), instruments, actions, calendar)
    additions = _shares()
    history = cn_financial._latest(pd.concat([cn_financial.load_shares(),additions]),"end_date")
    print("supplement",len(extra[extra.code.isin(GAPS)]),"sessions",extra.date.nunique(),
          "codes",extra.code.nunique(),"quotes",len(extra),"ST",extra.is_st.sum(),
          "suspended",extra.suspended.sum(),"share_events",len(additions),"history",len(history))
    path = ROOT/"2026.parquet"
    if not path.exists():
        with path.open("xb") as stream:
            extra.to_parquet(stream,index=False,compression="zstd")
    pd.testing.assert_frame_equal(pd.read_parquet(path),extra,check_exact=True)
    manifest = dict(start=START,end=END,base=cn_daily.CHECKS,flags=cn_daily.ST_HASH,
                    supplement=dict(provider="BaoStock",fields=cn_st.FIELDS,adjustflag="3",
                                    sdk_sha256=cn_st.SHA,start="2025-12-01"),
                    files={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
                           for p in [path,*ROOT.glob("*.csv"),*(ROOT/"shares").glob("*.json")]})
    index = ROOT/"manifest.json"
    if not index.exists():
        with index.open("x",encoding="utf8") as f:
            json.dump(manifest,f,sort_keys=True,indent=2)
    if json.loads(index.read_bytes()) != manifest:
        raise ValueError("extension inputs changed")


def _verify():
    manifest = json.loads((ROOT/"manifest.json").read_bytes())
    if (manifest["start"]!=START or manifest["end"]!=END or manifest["base"]!=cn_daily.CHECKS
            or manifest["flags"]!=cn_daily.ST_HASH or "2026.parquet" not in manifest["files"]):
        raise ValueError("unexpected extension metadata")
    for key,digest in manifest["files"].items():
        cn_daily.verify(ROOT/key,digest)


def load_extra():
    _verify()
    return pd.read_parquet(ROOT/"2026.parquet")


def load_share_history():
    _verify()
    return cn_financial._latest(pd.concat([cn_financial.load_shares(),_shares()]),"end_date")


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    prepare(parser.parse_args().fetch)

