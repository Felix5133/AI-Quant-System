"""Historical risk flags and raw quotes for names missing in the daily snapshot."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
import pandas as pd


ROOT = Path("data/ashare/st")
WHEEL = ROOT / "baostock-0.9.4-py3-none-any.whl"
SHA = "0bf71c6069ab5890ff3596632f9c3f8f1fbc6bfcac582c2f9d6a5c11ab2cfaf8"
FIELDS = "date,code,open,close,amount,isST,tradestatus,preclose"
START, END = "2021-04-01", "2025-12-31"


def roster():
    stocks = pd.read_parquet(ROOT.parent / "daily/stock_basic.parquet")
    missing = stocks[pd.to_datetime(stocks.out_date) >= "2021-05-17"]
    return dict(zip(missing.stock_code, missing.exchange + "." + missing.stock_code))


def fetch():
    if hashlib.sha256(WHEEL.read_bytes()).hexdigest() != SHA:
        raise ValueError("SDK fingerprint mismatch")
    sys.path.insert(0, str(WHEEL))
    import baostock as bs
    socket.setdefaulttimeout(10)
    if bs.login().error_code != "0":
        raise RuntimeError("cannot open anonymous market data session")
    try:
        for i, (code, symbol) in enumerate(roster().items()):
            path = ROOT / f"{code}.csv"
            if path.exists():
                continue
            time.sleep(.2)
            response = bs.query_history_k_data_plus(symbol, FIELDS, start_date=START,
                end_date=END, frequency="d", adjustflag="3")
            if response.error_code != "0":
                raise RuntimeError((symbol, response.error_code, response.error_msg))
            frame = response.get_data()
            if response.error_code != "0" or list(frame) != FIELDS.split(","):
                raise RuntimeError((symbol, response.error_code, response.error_msg))
            frame.to_csv(path, index=False, mode="x")
            if not i % 10 or frame.empty:
                print(i, code, len(frame), flush=True)
    finally:
        bs.logout()


def normalize(frame, symbol):
    """Date-local observations in raw CNY. Never fill forward a missing flag."""
    if (list(frame) != FIELDS.split(",") or not frame.code.eq(symbol).all()
            or not frame.isST.isin([0, 1]).all() or not frame.tradestatus.isin([0, 1]).all()):
        raise ValueError(f"malformed code or status for {symbol}")
    data = frame.rename(columns={"preclose":"pre_close", "isST":"is_st"}).copy()
    data["date"] = pd.to_datetime(data.date, format="%Y-%m-%d")
    if (not data.date.between(START, END).all() or data.date.duplicated().any()
            or not data.date.is_monotonic_increasing or data.date.dt.dayofweek.ge(5).any()):
        raise ValueError(f"unexpected trading dates for {symbol}")
    data["code"] = symbol[-6:]
    data["is_st"] = data.is_st.astype(bool)
    data["suspended"] = data.pop("tradestatus").eq(0)
    data.loc[data.suspended, "amount"] = 0.
    # Halted rows can lack all quote fields (e.g. a terminal suspension).
    # Leave them missing. Only tradeable rows are eligible to repair quotes.
    check = data.loc[~data.suspended, ["open", "close", "amount", "pre_close"]].astype(float)
    if not np.isfinite(check).all().all() or check.le(0).any().any():
        raise ValueError(f"bad raw prices or turnover for {symbol}")
    return data


def load_st(*, seal=False):
    """Verify the complete local snapshot without importing the provider SDK."""
    manifest = dict(provider="BaoStock", version="0.9.4", sdk_sha256=SHA,
                    fields=FIELDS, frequency="d", adjustflag="3", start=START, end=END,
                    files={})
    frames = []
    for code, symbol in roster().items():
        path = ROOT / f"{code}.csv"
        payload = path.read_bytes()
        frame = normalize(pd.read_csv(io.BytesIO(payload)), symbol)
        if frame.empty:
            raise ValueError(f"empty market history for {symbol}")
        manifest["files"][symbol] = dict(rows=len(frame), sha256=hashlib.sha256(payload).hexdigest())
        frames.append(frame)
    index = ROOT / "manifest.json"
    if seal and not index.exists():
        with index.open("x", encoding="utf8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
    if manifest != json.loads(index.read_bytes()):
        raise ValueError("historical risk-flag snapshot changed")
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        for attempt in range(4):
            try:
                fetch()
                break
            except RuntimeError as error:
                if attempt == 3 or "10002007" not in str(error):
                    raise
                print("Read failed, reconnecting", error, flush=True)
                time.sleep(2**attempt)
    data = load_st(seal=args.fetch)
    print(data.groupby(data.date.dt.year).agg(
        names=("code","nunique"), observations=("code","size"),
        risk=("is_st","sum"), halts=("suspended","sum")))
