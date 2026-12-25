"""Read-only BaoStock five-minute public bars. Never overwrite a response."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import io
import json
from hashlib import sha256
from pathlib import Path
import socket
import sys
import time

import numpy as np
import pandas as pd

from scripts.cn_st import SHA, WHEEL

ROOT = Path("data/ashare/r5_bars")
REQUEST = Path("experiments/1d7ad0bd235b44cfa3750f25c6b1bd7e/requests.csv")
PIN = "42d8e1ee05a8f5860dfe22ebd50dc4a48900eea01d80962918f8d4a4566c9bbe"
FIELDS = "date,time,code,open,high,low,close,volume,amount,adjustflag"


def requests():
    data = REQUEST.read_bytes()
    if sha256(data).hexdigest()!=PIN:
        raise ValueError("unexpected request list")
    return list(pd.read_csv(io.BytesIO(data),dtype=str).itertuples(index=False,name=None))


def symbol(code):
    return ("sh." if code.startswith("6") else "sz.")+code


def download(items):
    if sha256(WHEEL.read_bytes()).hexdigest()!=SHA:
        raise ValueError("unexpected SDK")
    sys.path.insert(0,str(WHEEL))
    import baostock as bs
    socket.setdefaulttimeout(8)
    if bs.login().error_code!="0":
        raise RuntimeError("anonymous data session failed")
    try:
        for i,(date,code) in enumerate(items):
            target = ROOT/f"{date}-{code}.csv"
            if target.exists():
                continue
            time.sleep(.18)
            result = bs.query_history_k_data_plus(symbol(code),FIELDS,start_date=date,
                end_date=date,frequency="5",adjustflag="3")
            if result.error_code!="0":
                raise RuntimeError((date,code,result.error_code))
            x = result.get_data()
            if result.error_code!="0" or list(x)!=FIELDS.split(","):
                raise RuntimeError((date,code,result.error_code))
            x.to_csv(target,index=False,mode="x")
            if not i%40 or len(x)!=48:
                print(i,date,code,len(x),flush=True)
    finally:
        bs.logout()


def fetch():
    ROOT.mkdir(parents=True,exist_ok=True)
    for attempt in range(3):
        pending = [(d,c) for d,c in requests() if not (ROOT/f"{d}-{c}.csv").exists()]
        if not pending:
            return
        try:
            with ProcessPoolExecutor(max_workers=2) as workers:
                list(workers.map(download,[pending[::2],pending[1::2]]))
            return
        except (OSError,RuntimeError):
            if attempt==2:
                raise
            time.sleep(2**attempt)


def normalize(frame):
    """Validate every observed session. Empty archive responses remain missing."""
    data = frame.copy()
    if (list(data)!=FIELDS.split(",") or data.isna().any().any()
            or not data.adjustflag.eq("3").all()):
        raise ValueError("invalid unadjusted minute fields")
    data["code"] = data.code.str[3:]
    data["date"] = pd.to_datetime(data.date,format="%Y-%m-%d")
    data["time"] = pd.to_datetime(data.time,format="%Y%m%d%H%M%S%f")
    expected = pd.to_timedelta([*range(575,691,5),*range(785,901,5)],unit="min").to_numpy()
    observed = (data.time-data.date).to_numpy()
    if (data.empty or data.duplicated(["time","code"]).any()
            or not data.groupby(["date","code"]).size().eq(48).all()
            or not np.array_equal(observed,np.tile(expected,len(data)//48))):
        raise ValueError("misplaced or missing bar")
    cols = ["open","high","low","close","volume","amount"]
    data[cols] = data[cols].astype(float)
    if (not np.isfinite(data[cols]).all().all() or not data[cols[:4]].gt(0).all().all()
            or not data[cols[4:]].ge(0).all().all() or data.volume.mod(1).ne(0).any()
            or data.volume.eq(0).ne(data.amount.eq(0)).any()
            or data.low.gt(data[["open","close"]].min(axis=1)).any()
            or data.high.lt(data[["open","close"]].max(axis=1)).any()):
        raise ValueError("invalid price or flow")
    data["volume"] = data.volume.astype("int64")
    return data.drop(columns="adjustflag").reset_index(drop=True)


def load_bars(*,seal=False):
    """Return only the seven completed 5-minute bars from 09:35 to 10:05 local."""
    meta = dict(provider="BaoStock",sdk=SHA,request=PIN,frequency="5",adjustflag="3",files={})
    frames = []
    for date,code in requests():
        path = ROOT/f"{date}-{code}.csv"
        payload = path.read_bytes()
        frame = pd.read_csv(io.BytesIO(payload),dtype=str)
        if (list(frame)!=FIELDS.split(",") or not frame.code.eq(symbol(code)).all()
                or not frame.date.eq(date).all()):
            raise ValueError(f"misfiled response {path.name}")
        meta["files"][path.name] = dict(sha256=sha256(payload).hexdigest(),rows=len(frame))
        frames.append(frame)
    x = normalize(pd.concat(frames,ignore_index=True))
    index = ROOT/"manifest.json"
    if seal and not index.exists():
        with index.open("x",encoding="utf8") as stream:
            json.dump(meta,stream,indent=2,sort_keys=True)
    if meta!=json.loads(index.read_bytes()):
        raise ValueError("altered minute archive")
    return x[x.time-x.date<=pd.Timedelta(hours=10,minutes=5)].reset_index(drop=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--seal",action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    data = load_bars(seal=args.seal or args.fetch)
    print(len(requests()),len(data)//7,len(data))
