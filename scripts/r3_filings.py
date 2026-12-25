"""Dated primary statement cash amounts and archived CPD/F10 earnings, research only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from scripts.cn_financial import API, read_page
from scripts.cn_quarter import load_quarter, load_seed, PERIODS, SEED_PERIODS

ROOT = Path("data/ashare/r3_filings")
PERIODS_ALL = SEED_PERIODS+PERIODS


def endpoint(period, page):
    query = f"(REPORT_DATE='{period}')" + '(SECURITY_TYPE_CODE in ("058001001","058001008"))'
    return API+"?"+urlencode(dict(
        reportName="RPT_DMSK_FN_CASHFLOW", columns="SECUCODE,REPORT_DATE,NOTICE_DATE,DATA_STATE,NETCASH_OPERATE",
        pageNumber=page, pageSize=500,
        sortColumns="SECURITY_CODE", sortTypes="1", source="WEB",client="WEB",filter=query))


def fetch_period(period,fetch,root):
    def page(n):
        url = endpoint(period,n)
        return read_page(root/"cash"/f"{period}-{n:03}.json",url,fetch)
    first = page(1)
    rows = list(first["data"])
    for n in range(2,first["pages"]+1):
        nxt = page(n)
        if nxt["count"]!=first["count"] or nxt["pages"]!=first["pages"]:
            raise ValueError(f"pagination drift {period}")
        rows.extend(nxt["data"])
    if not rows or len(rows)!=first["count"]:
        raise ValueError(f"incomplete cash statement {period}")
    data = pd.DataFrame(rows)
    if data.SECUCODE.duplicated().any() or not pd.to_datetime(data.REPORT_DATE).eq(period).all():
        raise ValueError(f"duplicate securities or misplaced period {period}")
    if fetch:
        print(period,len(data),flush=True)
    return data


def cash_history(fetch=False,root=ROOT):
    with ThreadPoolExecutor(4) as pool:
        return pd.concat(list(pool.map(lambda p: fetch_period(p,fetch,root),PERIODS_ALL)),ignore_index=True)


def archived_f10(root):
    # cn_quarter's manifest authenticates the prior filing archives at load.
    rows = []
    for directory in ("quarter","quarter_seed","financial"):
        for path in sorted((root.parent/directory/"f10").glob("*.json")):
            envelope = json.loads(path.read_text(encoding="utf8"))
            if sha256(envelope["body"].encode()).hexdigest()!=envelope["sha256"]:
                raise ValueError("altered cash supplement")
            rows.extend(json.loads(envelope["body"])["result"]["data"])
    return pd.DataFrame(rows)


def dated_cash(raw, source):
    frame = raw[raw.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)")].copy()
    frame["code"] = frame.SECUCODE.str[:6]
    frame["report_date"] = pd.to_datetime(frame.REPORT_DATE).dt.normalize()
    frame["cash_date"] = pd.to_datetime(frame.NOTICE_DATE).dt.normalize()
    if source=="F10":
        update = pd.to_datetime(frame.UPDATE_DATE).dt.normalize()
        if update.isna().any() or frame.cash_date.isna().any():
            raise ValueError("undated supplement")
        frame["cash_date"] = frame.cash_date.where(frame.cash_date.ge(update),update)
        frame["cash"] = frame.NETCASH_OPERATE_PK.astype(float)
    else:
        frame["cash"] = frame.NETCASH_OPERATE.astype(float)
    if (frame[["report_date","cash_date"]].isna().any().any() or
            frame.cash_date.le(frame.report_date).any() or
            np.isinf(frame.cash).any() or frame.duplicated(["code","report_date"]).any()):
        raise ValueError("invalid or ambiguous cash statement")
    frame["cash_source"] = source
    return frame[["code","report_date","cash","cash_date","cash_source"]]


def combine(earnings, direct, supplement):
    keys = ["code","report_date"]
    all_cash = pd.concat([dated_cash(direct,"DMSK"),dated_cash(supplement,"F10")])
    all_cash = all_cash.dropna(subset=["cash"]).drop_duplicates(keys,keep="first")
    data = earnings.merge(all_cash,on=keys,how="left",validate="1:1")
    data["available_date"] = data[["notice_date","update_date","entry_date","cash_date"]].max(axis=1)
    data["book"] = data.bps*data.report_shares
    if (data[["report_date","notice_date","update_date"]].isna().any().any() or
            data.notice_date.le(data.report_date).any() or
            np.isinf(data[["profit","book"]]).any().any()):
        raise ValueError("invalid earnings statement")
    return data.sort_values(["available_date","code","report_date"]).reset_index(drop=True)


def _hashes(root):
    files = [*(root/"cash").glob("*.json")]
    for parent in ("quarter","quarter_seed","extension"):
        files.append(root.parent/parent/"manifest.json")
    return {p.relative_to(root.parent).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def _current_books(data, root):
    """Read-time correction only. The archived 2026 share join stops on Sep 30."""
    from scripts import cn_financial

    fields = cn_financial.REPORTS["shares"][2]
    raw = cn_financial.read_year("shares",2026,root=root.parent/"extension")
    events = raw.loc[raw.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)"),
                     ["SECUCODE", *fields]].rename(columns=fields)
    events["code"] = events.SECUCODE.str[:6]
    for col in ["notice_date","end_date"]:
        events[col] = pd.to_datetime(events[col]).dt.normalize()
    if (not events.end_date.dt.year.eq(2026).all() or events.notice_date.isna().any()
            or not events.shares.gt(0).all() or not np.isfinite(events.shares).all()
            or (events.a_shares>events.shares).any()):
        raise ValueError("invalid 2026 share event")
    events["available_date"] = events[["notice_date","end_date"]].max(axis=1)
    # Only share changes effective by period-end and known at earnings disclosure
    # qualify. Keep the archived prior-year count if no 2026 event qualifies.
    current = data.loc[data.report_date.dt.year.eq(2026)].copy()
    current["row"] = current.index
    matched = cn_financial._annual_events(current,events).set_index("row")
    corrected = data.copy()
    corrected.loc[matched.index,"report_shares"] = matched.report_shares
    corrected["book"] = corrected.bps*corrected.report_shares
    return corrected


def prepare(fetch=False,root=ROOT):
    from scripts.cn_financial import _share_events, _latest
    from scripts.cn_extension import _shares, _verify
    _verify()
    filings = pd.concat([load_seed(),load_quarter()],ignore_index=True)
    extra = filings[filings.report_date.dt.year==2026]
    shares = pd.concat([_share_events(root.parent/"financial"),_shares()],ignore_index=True)
    parts = []
    for date, group in extra.groupby("report_date"):
        eligible = _latest(shares[shares.end_date<=date],"end_date")
        parts.append(pd.merge_asof(group.drop(columns="report_shares").sort_values("available_date"),
            eligible[["code","available_date","shares"]],by="code",on="available_date",
            direction="backward").rename(columns={"shares":"report_shares"}))
    latest = pd.concat(parts,ignore_index=True)[extra.columns]
    filings = pd.concat([filings[filings.report_date.dt.year<2026], latest],ignore_index=True)
    data = combine(filings,cash_history(fetch,root),archived_f10(root))
    path = root/"filings.parquet"
    if fetch and not path.exists():
        with path.open("xb") as stream:
            data.to_parquet(stream,index=False,compression="zstd")
    pd.testing.assert_frame_equal(data,pd.read_parquet(path),check_exact=True)
    metadata = dict(files=_hashes(root), rows=len(data),sha256=sha256(path.read_bytes()).hexdigest())
    index = root/"manifest.json"
    if fetch and not index.exists():
        with index.open("x",encoding="utf8") as f:
            json.dump(metadata,f,indent=2,sort_keys=True)
    if metadata!=json.loads(index.read_bytes()):
        raise ValueError("filing archive changed")
    return _current_books(data,root)


def load_filings(root=ROOT):
    """Cumulative CNY amounts. Filter available_date strictly before any signal.

    DMSK notice dates may be revision dates. Original earnings publication
    alone does not timestamp the values in these latest-version snapshots.
    Missing cash is not estimated or zero-filled. Book is a proxy, refreshed
    in memory for 2026 using share notices through each earnings release.
    """
    metadata = json.loads((root/"manifest.json").read_bytes())
    path = root/"filings.parquet"
    if (_hashes(root)!=metadata["files"] or
            sha256(path.read_bytes()).hexdigest()!=metadata["sha256"]):
        raise ValueError("changed statements")
    from scripts.cn_extension import _verify
    _verify()
    return _current_books(pd.read_parquet(path),root)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    data = prepare(parser.parse_args().fetch)
    print(data.shape, data.code.nunique(), data.cash_source.value_counts(dropna=False))
