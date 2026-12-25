"""Point-in-time constraints for historical interim and annual filings.

Reuse archived 2018-25 FY reports. For interim filings, fetch the main
disclosure summary by period plus F10 for missing historical listings.
All flows are cumulative year-to-date. No current industry is exported.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.cn_financial import REPORTS, _annual_events, _share_events, read_page, read_year, url

ROOT = Path("data/ashare/quarter")
PERIODS = tuple(f"{year}-{suffix}" for year in range(2018, 2027)
                for suffix in ("03-31", "06-30", "09-30", "12-31")
                if not (year == 2026 and suffix == "12-31"))
SEED = ROOT.parent / "quarter_seed"
SEED_PERIODS = ("2017-03-31", "2017-06-30", "2017-09-30", "2017-12-31")
VALUES = ["roe", "ocfps", "eps", "bps", "profit"]


def interim(period, fetch=False, root=ROOT):
    year = int(period[:4])

    def page(kind, number, codes=()):
        endpoint = url(kind, year, 1 if codes else number, codes).replace(
            f"{year}-12-31", period)
        path = root / kind / f"{period}-{number:03}.json"
        return read_page(path, endpoint, fetch)

    initial = page("annual", 1)
    rows = initial["data"].copy()
    for n in range(2, initial["pages"] + 1):
        result = page("annual", n)
        if result["count"] != initial["count"] or result["pages"] != initial["pages"]:
            raise ValueError(f"pagination drift at {period}")
        rows.extend(result["data"])
    if not rows or len(rows) != initial["count"]:
        raise ValueError(f"incomplete quarter {period}")
    base = pd.DataFrame(rows)

    roster = pd.read_parquet(root.parent / "daily/stock_basic.parquet")
    out = pd.to_datetime(roster.out_date)
    active = roster[(out.isna() | (out > period)) & (pd.to_datetime(roster.ipo_date) <= period)]
    missing = sorted(set(active.stock_code) - set(base.SECUCODE.str[:6]))
    extra = []
    for i in range(0, len(missing), 50):
        codes = missing[i:i+50]
        chunk = page("f10", i//50+1, codes)
        if (len(chunk["data"]) != chunk["count"] or chunk["count"] > len(codes)
                or any(r["SECUCODE"][:6] not in codes for r in chunk["data"])):
            raise ValueError(f"invalid supplemental reports at {period}")
        extra.extend(chunk["data"])
    return base, pd.DataFrame(extra, columns=["SECUCODE", *REPORTS["f10"][2]])


def read_period(period, fetch=False, root=ROOT):
    if period.endswith("-12-31"):
        tables = [read_year(k, int(period[:4]), root=root.parent / "financial")
                  for k in ("annual","f10")]
    else:
        tables = interim(period, fetch, root)
    if fetch:
        print(period, *[len(t) for t in tables], flush=True)
    return normalize(tables, period)


def normalize(tables, period):
    frames = []
    for kind, table in zip(("annual","f10"), tables):
        if table.empty:
            continue
        table = table.rename(columns=REPORTS[kind][2])
        table = table.loc[table.SECUCODE.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)")].copy()
        dates = ["report_date", "notice_date", "update_date"]
        if kind == "annual":
            dates.append("entry_date")
        for col in dates:
            table[col] = pd.to_datetime(table[col], errors="raise").dt.normalize()
        if (table[dates].isna().any().any() or not table.report_date.eq(pd.Timestamp(period)).all()
                or not table.notice_date.gt(table.report_date).all()):
            raise ValueError(f"invalid {kind} report timing for {period}")
        table["available_date"] = table[dates[1:]].max(axis=1)
        table["source"] = "CPD" if kind=="annual" else "F10"
        table["code"] = table.SECUCODE.str[:6]
        table[VALUES] = table[VALUES].astype(float)
        if np.isinf(table[VALUES].to_numpy()).any():
            raise ValueError(f"non-finite {kind} data for {period}")
        frames.append(table[["code", "source", *dates, "available_date", *VALUES]])
    result = pd.concat(frames, ignore_index=True)
    if result.empty or result.code.duplicated().any():
        raise ValueError(f"duplicate or empty period {period}")
    return result


def _fingerprint(root):
    files = sorted([*(root/"annual").glob("*.json"), *(root/"f10").glob("*.json"),
                    *(root.parent/"financial").glob("*/*.json"),
                    root.parent/"daily/stock_basic.parquet"])
    return {f.relative_to(root.parent).as_posix():sha256(f.read_bytes()).hexdigest() for f in files}


def prepare(fetch=False, root=ROOT, periods=PERIODS):
    with ThreadPoolExecutor(max_workers=4) as pool:
        tables = list(pool.map(lambda p: read_period(p, fetch, root), periods))
    data = pd.concat(tables, ignore_index=True)
    if data.duplicated(["code", "report_date"]).any():
        raise ValueError("ambiguous filing")
    # Rebuild period-end shares from announcements known by the report's
    # conservative availability date. Do not infer shares from current quotes.
    data["report_shares"] = np.nan
    shares = _share_events(root.parent / "financial")
    joined = _annual_events(data, shares)
    joined.loc[joined.report_date.dt.year > 2025, "report_shares"] = np.nan
    joined = joined.sort_values(["available_date","code","report_date"]).reset_index(drop=True)
    path = root/"quarter.parquet"
    if fetch and not path.exists():
        with path.open("xb") as f:
            joined.to_parquet(f, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(path), joined, check_exact=True)
    metadata = dict(files=_fingerprint(root), observations=len(joined),
                    sha256=sha256(path.read_bytes()).hexdigest())
    index = root/"manifest.json"
    if fetch and not index.exists():
        with index.open("x", encoding="utf8") as f:
            json.dump(metadata, f, indent=2, sort_keys=True)
    if metadata != json.loads(index.read_bytes()):
        raise ValueError("changed quarterly filings")
    return joined


def load_quarter(root=ROOT):
    """All periods. Use max(available_date, protocol embargo) strictly before signal."""
    index = json.loads((root/"manifest.json").read_bytes())
    path = root/"quarter.parquet"
    if (_fingerprint(root) != index["files"] or
            sha256(path.read_bytes()).hexdigest() != index["sha256"]):
        raise ValueError("quarterly snapshot fingerprint mismatch")
    return pd.read_parquet(path)


def load_seed():
    """2017 statements required to form the earliest complete trailing windows."""
    return load_quarter(SEED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--seed", action="store_true")
    args = parser.parse_args()
    data = prepare(args.fetch, SEED, SEED_PERIODS) if args.seed else prepare(args.fetch)
    print(data.groupby(["report_date","source"]).size().unstack())
