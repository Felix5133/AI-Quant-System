"""Public ETF daily bars. The raw Tencent snapshots include unneeded fields,
so only the requested daily arrays are eligible for research.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd


ROOT = Path("data/ashare/etf")
CODES = ("510300", "510500", "512100")
PERIODS = (("2016-11-04", "2018-12-31"), ("2018-12-01", "2020-12-31"),
           ("2020-12-01", "2022-12-31"), ("2022-12-01", "2024-12-31"),
           ("2024-12-01", "2026-11-30"))
BASE = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param="
DIVIDEND_URL = "https://fundf10.eastmoney.com/fhsp_{}.html"
DIVIDEND_COUNTS = {"510300":10, "510500":4, "512100":2}
# Effective at first tradable open following the share conversion.
# https://pdf.dfcfw.com/pdf/H2_AN202208291577764682_1.pdf
# https://www.sse.com.cn/disclosure/fund/announcement/c/new/2022-09-05/512100_20220905_1_UJdHwEYe.pdf
SPLITS = {"510500":("2022-08-29",1.14539), "512100":("2022-09-05",.36555)}


def _daily(blob, symbol, adjustment, start, end):
    body = json.loads(blob)
    if body["code"] != 0 or body["msg"]:
        raise ValueError("Tencent rejected query")
    rows = body["data"]["sh"+symbol][adjustment+"day"]
    df = pd.DataFrame([r[:6] for r in rows], columns=["date","open","close","high","low","volume"])
    idx = pd.DatetimeIndex(pd.to_datetime(df.pop("date"),format="%Y-%m-%d"))
    if (len(idx) < 400 or not idx.is_monotonic_increasing or not idx.is_unique
            or idx[0] < pd.Timestamp(start) or idx[-1] > pd.Timestamp(end)
            or idx[0] > pd.Timestamp(start)+pd.Timedelta(days=10)
            or idx[-1] < pd.Timestamp(end)-pd.Timedelta(days=10) or (idx.dayofweek > 4).any()):
        raise ValueError(f"incomplete or unordered ETF history {symbol} {start} {end}: {len(idx)}")
    df = df.astype(float)
    df.index = idx
    if (not np.isfinite(df.to_numpy()).all() or df.low.min() <= 0 or df.volume.min() < 0
            or (df.high < df[["open","close"]].max(axis=1)).any()
            or (df.low > df[["open","close"]].min(axis=1)).any()):
        raise ValueError(f"bad ETF prices {symbol} {start}")
    return df


def _archive(args, fetch=False):
    symbol, adjustment, (start, end) = args
    url = f"{BASE}sh{symbol},day,{start},{end},640,{adjustment}"
    path = ROOT / f"{symbol}-{start}-{end}-{adjustment or 'raw'}.json"
    meta = path.with_suffix(".meta")
    if fetch and not path.exists() and not meta.exists():
        raw = subprocess.check_output(["curl.exe","-fsS","--max-time","20","--retry","2",url])
        _daily(raw, symbol, adjustment, start, end)
        with path.open("xb") as out:
            out.write(raw)
        with meta.open("x") as out:
            json.dump(dict(url=url, sha256=sha256(raw).hexdigest()), out)
    blob = path.read_bytes()
    if json.loads(meta.read_bytes()) != dict(url=url, sha256=sha256(blob).hexdigest()):
        raise ValueError(f"changed ETF archive {path}")
    return _daily(blob, symbol, adjustment, start, end)


def fetch_etfs():
    ROOT.mkdir(parents=True, exist_ok=True)
    args = list(product(CODES, ("", "hfq"), PERIODS))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(_archive, arg, True) for arg in args]
        for arg, job in zip(args, jobs):
            print(arg, len(job.result()), flush=True)
    for symbol in CODES:
        path = ROOT / f"{symbol}-distribution.html"
        url = DIVIDEND_URL.format(symbol)
        if not path.exists() and not path.with_suffix(".meta").exists():
            blob = subprocess.check_output(["curl.exe","-fsS","--max-time","20","--retry","2",url])
            with path.open("xb") as out:
                out.write(blob)
            with path.with_suffix(".meta").open("x") as out:
                json.dump(dict(url=url, sha256=sha256(blob).hexdigest()), out)


def _dividends(symbol):
    path = ROOT / f"{symbol}-distribution.html"
    raw = path.read_bytes()
    meta = dict(url=DIVIDEND_URL.format(symbol), sha256=sha256(raw).hexdigest())
    if json.loads(path.with_suffix(".meta").read_bytes()) != meta:
        raise ValueError("modified distribution history")
    dates = re.findall(r"<td>([0-9-]{10})</td><td>每10份派现金([0-9.]+)元</td><td>([0-9-]{10})</td>",
                       raw.decode("utf8"))
    rows = [(pd.Timestamp(d),float(cash)/10,pd.Timestamp(pay)) for d,cash,pay in dates
            if PERIODS[0][0] <= d <= PERIODS[-1][1]]
    if len(rows) != DIVIDEND_COUNTS[symbol] or len({r[0] for r in rows})!=len(rows):
        raise ValueError("missing or duplicated distribution")
    return rows


def _join(symbol, adjustment):
    parts = [_archive((symbol,adjustment,p)) for p in PERIODS]
    for left,right in zip(parts,parts[1:]):
        overlap = left.loc[right.index[0]:]
        if len(overlap)<10 or not overlap.equals(right.loc[:left.index[-1]]):
            raise ValueError("inconsistent overlapping quote windows")
    joined = pd.concat(parts)
    return joined[~joined.index.duplicated()].copy()


def _adjust(df, dividends, split):
    df = df.copy()
    df["split"], df["dividend"], df["pay_date"] = 1., 0., pd.NaT
    if split:
        day, ratio = split
        if pd.Timestamp(day) not in df.index or ratio <= 0:
            raise ValueError("invalid conversion")
        df.loc[day,"split"] = ratio
    for day, cash, pay in dividends:
        if day not in df.index or cash<=0 or pay < day:
            raise ValueError("invalid distribution")
        df.loc[day,"dividend"] = cash
        df.loc[day,"pay_date"] = pay
    # Value old shares plus accrued dividend at each open and close. Reference
    # series reinvests at ex-date close. For trading use raw prices and pay dates.
    before = (df.split + df.dividend/df.close).cumprod().shift(fill_value=1.)
    for field in ("open","close"):
        df["adj_"+field] = before*(df[field]*df.split+df.dividend)
    return df


def load_etfs():
    frames = {}
    for symbol in CODES:
        bars = _adjust(_join(symbol,""),_dividends(symbol),SPLITS.get(symbol))
        provider = _join(symbol,"hfq")
        if (not bars.index.equals(provider.index) or (bars.volume<=0).any()
                or bars.adj_close.pct_change().abs().max()>.11):
            raise ValueError(f"suspicious quote series {symbol}")
        frames[symbol] = bars
    idx = frames["510300"].index
    if (not idx.equals(frames["510500"].index) or idx[0]!=pd.Timestamp("2016-11-04")
            or idx[-1]!=pd.Timestamp("2026-11-30") or len(idx)!=2446
            or not idx.drop(pd.Timestamp("2022-09-02")).equals(frames["512100"].index)):
        raise ValueError("unexpected ETF session gap")
    return frames


if __name__ == "__main__":
    fetch_etfs()
    for symbol, frame in load_etfs().items():
        print(symbol, len(frame), frame.index[0],frame.index[-1], (frame.dividend>0).sum())
