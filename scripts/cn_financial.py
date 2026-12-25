"""Read-only Eastmoney annual disclosures and dated changes to total shares."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlencode

import numpy as np
import pandas as pd

ROOT = Path("data/ashare/financial")
API = "https://datacenter-web.eastmoney.com/api/data/v1/get"
REPORTS = {
    "f10": ("RPT_F10_FINANCE_MAINFINADATA", "REPORT_DATE", {
        "NOTICE_DATE": "notice_date", "REPORT_DATE": "report_date",
        "UPDATE_DATE": "update_date", "EPSJB": "eps", "EPSKCJB": "deduct_eps",
        "BPS": "bps", "ROEJQ": "roe", "MGJYXJJE": "ocfps",
        "PARENTNETPROFIT": "profit", "TOTAL_SHARE": "report_shares",
        "NETCASH_OPERATE_PK": "ocf", "TOTAL_ASSETS_PK": "assets",
    }),
    "annual": ("RPT_LICO_FN_CPD", "REPORTDATE", {
        "NOTICE_DATE": "notice_date", "REPORTDATE": "report_date",
        "UPDATE_DATE": "update_date", "EITIME": "entry_date",
        "BASIC_EPS": "eps", "DEDUCT_BASIC_EPS": "deduct_eps", "BPS": "bps",
        "WEIGHTAVG_ROE": "roe", "MGJYXJJE": "ocfps",
        "PARENT_NETPROFIT": "profit", "PUBLISHNAME": "industry",
    }),
    "shares": ("RPT_F10_EH_EQUITY", "END_DATE", {
        "NOTICE_DATE": "notice_date", "END_DATE": "end_date",
        "TOTAL_SHARES": "shares", "TOTAL_A_SHARES": "a_shares", "IS_USE": "is_use",
    }),
}


def url(kind, year, page, codes=()):
    report, date, fields = REPORTS[kind]
    dates = (f"({date}='{year}-12-31')" if kind != "shares" else
             f"({date}>='{year}-01-01')({date}<'{year+1}-01-01')")
    if codes:
        dates += '(SECURITY_CODE in (' + ','.join(f'"{c}"' for c in codes) + '))'
    return API + "?" + urlencode(dict(
        reportName=report, columns="SECUCODE,SECURITY_TYPE_CODE," + ",".join(fields),
        pageNumber=page, pageSize=50 if kind == "f10" else 500,
        sortColumns="SECURITY_CODE" if kind != "shares"
        else "END_DATE,SECURITY_CODE", sortTypes="1" if kind != "shares" else "1,1",
        source="WEB", client="WEB",
        filter=dates + '(SECURITY_TYPE_CODE in ("058001001","058001008"))'))


def read_page(path, endpoint, fetch):
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            time.sleep(0.4 if not attempt else 2 ** attempt)
            try:
                raw = subprocess.check_output(
                    ["curl", "-q", "--max-time", "35", "-fsS", endpoint])
                reply = json.loads(raw)
                if not reply.get("success") or not reply.get("result"):
                    raise ValueError(reply.get("message"))
                break
            except (subprocess.CalledProcessError, ValueError) as exc:
                print("retry", path, str(exc)[:100], flush=True)
                if attempt == 3:
                    raise
        # A single immutable envelope preserves the exact payload and provenance.
        envelope = dict(url=endpoint, retrieved=datetime.now(timezone.utc).isoformat(),
                        sha256=sha256(raw).hexdigest(), body=raw.decode())
        with path.open("x", encoding="utf8") as stream:
            json.dump(envelope, stream, ensure_ascii=False)
    cached = json.loads(path.read_text(encoding="utf8"))
    if cached["url"] != endpoint or sha256(cached["body"].encode()).hexdigest() != cached["sha256"]:
        raise ValueError(f"corrupt or unexpected cache {path}")
    return json.loads(cached["body"])["result"]


def read_year(kind, year, fetch=False, root=ROOT):
    if kind == "f10":
        # Reconstruct the historical roster independently of current listing status.
        stocks = pd.read_parquet(root.parent / "daily/stock_basic.parquet")
        out = pd.to_datetime(stocks.out_date)
        active = stocks[(out.isna() | (out > f"{year}-12-31")) &
                        (pd.to_datetime(stocks.ipo_date) <= f"{year+1}-12-31")]
        base = read_year("annual", year, root=root)
        missing = sorted(set(active.stock_code) - set(base.SECUCODE.str[:6]))
        rows = []
        for i in range(0, len(missing), 50):
            codes = missing[i:i+50]
            part = read_page(root / kind / f"{year}-{i//50+1:03}.json",
                             url(kind, year, 1, codes), fetch)
            if (len(part["data"]) != part["count"] or part["count"] > len(codes)
                    or any(row["SECUCODE"][:6] not in codes for row in part["data"])):
                raise ValueError("unexpected supplemental report count")
            rows.extend(part["data"])
        if fetch:
            print(kind, year, len(rows), len(missing), flush=True)
        return pd.DataFrame(rows, columns=["SECUCODE", *REPORTS[kind][2]])

    def page(n):
        return read_page(root / kind / f"{year}-{n:03}.json", url(kind, year, n), fetch)
    first = page(1)
    rows = first["data"].copy()
    for n in range(2, first["pages"] + 1):
        part = page(n)
        if part["count"] != first["count"] or part["pages"] != first["pages"]:
            raise ValueError(f"page drift in {kind} {year}")
        rows.extend(part["data"])
    if not rows or len(rows) != first["count"]:
        raise ValueError(f"incomplete {kind} {year}")
    if fetch:
        print(kind, year, len(rows), flush=True)
    return pd.DataFrame(rows)


def _history(kind, root):
    frames = []
    _, _, fields = REPORTS[kind]
    first = 1995 if kind == "shares" else 2017
    for year in range(first, 2026):
        raw = read_year(kind, year, root=root)
        table = raw.loc[raw.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)"),
                        ["SECUCODE", *fields]].rename(columns={"SECUCODE":"symbol", **fields})
        for field in fields.values():
            if field.endswith("_date"):
                table[field] = pd.to_datetime(table[field], errors="raise").dt.normalize()
                if table[field].isna().any():
                    raise ValueError(f"{kind} missing {field}")
            elif field not in ("industry", "is_use"):
                if np.isinf(table[field].to_numpy(dtype=float)).any():
                    raise ValueError(f"{kind} non-finite {field}")
        period = table.end_date if kind == "shares" else table.report_date
        if not period.dt.year.eq(year).all() or (kind != "shares" and
                (not period.dt.is_year_end.all() or (table.notice_date <= period).any())):
            raise ValueError(f"invalid {kind} period {year}")
        frames.append(table.assign(code=table.symbol.str[:6], source=kind))
    return pd.concat(frames, ignore_index=True)


def _latest(table, period):
    """Keep a monotone, as-of joinable history, resolving late and simultaneous notices."""
    if table.duplicated(["code", period]).any():
        raise ValueError(f"duplicate {period}")
    table = table.sort_values(["available_date", "code", period])
    latest = table.groupby("code")[period].cummax()
    return (table[table[period].eq(latest)]
            .drop_duplicates(["code", "available_date"], keep="last")
            .reset_index(drop=True))


def _share_events(root):
    table = _history("shares", root)
    if not table.shares.gt(0).all() or (table.a_shares > table.shares).any():
        raise ValueError("invalid shares")
    # IS_USE is a present-day status. Excluding zeros would hide delisted names.
    table["available_date"] = table[["end_date", "notice_date"]].max(axis=1)
    return table.drop(columns="is_use")


def load_shares(root=ROOT):
    """Match strictly before signal date. Both total and A shares are in shares."""
    return _latest(_share_events(root), "end_date")


def _annual_events(table, events):
    table = table.copy()
    table["available_date"] = table[["notice_date", "update_date", "entry_date"]].max(axis=1)
    # Annual book value uses the share count at fiscal year-end. Only events
    # published by report availability may be consulted, not current shares.
    table = table.sort_values("report_date")
    annual = []
    for date, reports in table.groupby("report_date"):
        history = events[(events.end_date <= date) & (events.available_date <= reports.available_date.max())]
        latest = _latest(history, "end_date")
        matches = pd.merge_asof(reports.sort_values("available_date"),
                                latest[["available_date", "code", "shares"]],
                                by="code", on="available_date", direction="backward")
        matches["report_shares"] = matches.shares.combine_first(matches.report_shares)
        annual.append(matches.drop(columns="shares"))
    return pd.concat(annual, ignore_index=True)


def load_financial(root=ROOT, *, all_reports=False):
    """CNY per share, profit in CNY, ROE in percent. Use strictly before the signal.

    The fallback F10 table has no ingestion timestamp. Industry is a current
    classification, unsuitable for historical filters or trading signals.
    If applying an additional embargo use all_reports=True and resolve late
    notices only after the embargo, keeping the newest known period per code.
    """
    annual = pd.concat([_history("annual", root), _history("f10", root)], ignore_index=True)
    if annual.duplicated(["code", "report_date"]).any():
        raise ValueError("duplicate report_date")
    events = _annual_events(annual, _share_events(root))
    if all_reports:
        return events.sort_values(["available_date", "code", "report_date"]).reset_index(drop=True)
    return _latest(events, "report_date")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--first", type=int)
    parser.add_argument("--last", type=int, default=2025)
    parser.add_argument("--kind", choices=REPORTS)
    args = parser.parse_args()
    jobs = [(kind, year) for kind in ("annual", "shares", "f10")
            for year in range(args.first or (1995 if kind == "shares" else 2017), args.last + 1)
            if not args.kind or args.kind == kind]
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = [pool.submit(read_year, k, y, args.fetch) for k, y in jobs]
        for job in pending:
            job.result()
