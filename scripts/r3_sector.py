"""Historical CSRC industry snapshots via BaoStock. No current-membership fallback."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
import time

import pandas as pd

from scripts.cn_st import SHA, WHEEL

ROOT = Path("data/ashare/r3_sector")
FIELDS = ["updateDate", "code", "code_name", "industry", "industryClassification"]
SOURCE = ROOT.parent/"industry"
BASE = {
    "2019-11-01":"bfecfaa7273084262f8838235f1e429d6127ac5f81921cf19a2ec95947f38c99",
    "2020-11-01":"a8e30115fc7904edec6779768e1336b0c1c813205f87a2365e05a04b36cc73dc",
    "2025-11-01":"47c839630f78b69b23d0590850c156c076ce9a23a5cf5a0305612fd026ccb1fa",
}



def query(bs, day):
    request = bs.query_stock_industry(date=day)
    rows = []
    while request.error_code=="0" and request.next():
        rows.append(request.get_row_data())
    if request.error_code!="0" or len(rows)<3000 or len(rows)%2000==0:
        raise ValueError((day,request.error_code,len(rows)))
    frame = pd.DataFrame(rows,columns=request.fields)
    if list(frame)!=FIELDS or frame.updateDate.nunique()!=1 or frame.code.duplicated().any():
        raise ValueError("unexpected snapshot")
    return frame



DATES = tuple(f"{y}-11-01" for y in range(2019,2026))+("2026-05-01",)


def request_snapshot(day):
    if sha256(WHEEL.read_bytes()).hexdigest()!=SHA:
        raise ValueError("SDK fingerprint mismatch")
    sys.path.insert(0,str(WHEEL))
    import baostock as bs
    socket.setdefaulttimeout(6)
    if bs.login().error_code!="0":
        raise RuntimeError("public feed offline")
    try:
        frame=query(bs,day)
        print(day,frame.updateDate.iloc[0],len(frame),flush=True)
        with (ROOT/f"{day}.csv").open("x",encoding="utf8",newline="") as stream:
            frame.to_csv(stream,index=False)
    finally:
        bs.logout()


def fetch():
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    ROOT.mkdir(exist_ok=True,parents=True)
    def get(day):
        for attempt in range(3):
            if (ROOT/f"{day}.csv").exists() or day in BASE:
                break
            try:
                subprocess.run([sys.executable,"-m","scripts.r3_sector","--request",day],
                               check=True,timeout=38)
                break
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError):
                time.sleep(1+attempt)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(get,DATES))


# Keep detail codes for audit. Aggregate only within CSRC manufacturing.
FACTORIES = {
    "C13-15": range(13,16), "C16-19": range(16,20), "C20-24": range(20,25),
    "C25-26+28-29": (25,26,28,29), "C27": (27,), "C30": (30,),
    "C31-33": range(31,34), "C34-35": (34,35), "C36": (36,), "C37": (37,),
    "C38": (38,), "C39": (39,), "C40": (40,), "C41-43": (41,42,43)
}


def normalize(raw,day):
    if (list(raw)!=FIELDS or raw.empty or raw.code.duplicated().any()
            or not raw.industryClassification.eq("证监会行业分类").all()):
        raise ValueError("ambiguous or invalid industry snapshot")
    update = pd.to_datetime(raw.updateDate, format="%Y-%m-%d")
    cutoff = pd.Timestamp(day).as_unit("ns")
    if update.nunique()!=1 or update.isna().any() or update.max()>cutoff:
        raise ValueError("invalid publication vintage")
    selected = raw[raw.code.str.fullmatch(r"(?:sh\.6\d{5}|sz\.[03]\d{5})")].copy()
    selected["code"] = selected.code.str[-6:].replace({"300114":"302132"})
    selected["detail"] = selected.industry.str.strip()
    code = selected.detail.str.extract(r"^([A-S]\d{2})",expand=False)
    if (code.isna() & selected.detail.ne("")).any() or selected.code.duplicated().any():
        raise ValueError("unknown or conflicting historical label")
    selected["industry_code"] = code
    mapping = {f"C{i}": label for label,ids in FACTORIES.items() for i in ids}
    industry = code.str[0].where(code.str[0].ne("C"),code.map(mapping))
    if (industry.isna() & code.notna()).any():
        raise ValueError("unrecognized manufacturing group")
    selected["industry"] = industry
    selected["snapshot_date"] = update.iloc[0]
    selected["available_date"] = cutoff
    return selected[["code","available_date","snapshot_date","industry","detail","industry_code"]]


def load_sector(*,seal=False):
    """Use the most recent complete table strictly before each signal, without per-name carry."""
    frames = []
    index = ROOT/"manifest.json"
    manifest = dict(provider="BaoStock query_stock_industry", sdk_sha256=SHA, dates={})
    for day in DATES:
        path = (SOURCE if day in BASE else ROOT)/f"{day}.csv"
        checksum = sha256(path.read_bytes()).hexdigest()
        if day in BASE and checksum!=BASE[day]:
            raise ValueError("changed earlier baseline")
        table = normalize(pd.read_csv(path,keep_default_na=False),day)
        if len(table)<3000 or len(table)%2000==0:
            raise ValueError("incomplete table")
        manifest["dates"][day] = dict(sha256=checksum,rows=len(table),
            update=table.snapshot_date.iloc[0].strftime("%Y-%m-%d"))
        frames.append(table)
    if seal and not index.exists():
        with index.open("x",encoding="utf8") as f:
            json.dump(manifest,f,sort_keys=True,indent=2)
    if json.loads(index.read_bytes())!=manifest:
        raise ValueError("changed historical archive")
    return pd.concat(frames,ignore_index=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--request",choices=DATES)
    args=parser.parse_args()
    if args.request:
        request_snapshot(args.request)
    else:
        if args.fetch:
            fetch()
        data=load_sector(seal=args.fetch)
        print(data.groupby("available_date").agg(snapshot=("snapshot_date","first"),
            rows=("code","size"), classified=("industry","count"), sectors=("industry","nunique")))
