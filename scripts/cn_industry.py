"""Historical SW industry intervals from Qlib/Tushare, with external CSRC spot checks.

The vendor combines SW2014/SW2021. Labels are harmonized retrospectively and
dates are effective dates, not independently verified announcement timestamps.
Only use each whole, lagged snapshot. Do not carry individual rows forward.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess
import zlib

import pandas as pd


ROOT = Path("data/ashare/industry")
URL = "https://hf-mirror.com/datasets/joshuaxql/qlib_data/resolve/main/cn_data.zip"
SPAN = "876546293-876591190"
EXPECTED = "c453f795984bd739bceb5cf17609293dd049546a6c2e97aedeba856022834680"
# Ex ante economic groupings. Never infer them from returns or contemporary membership.
GROUPS = {
    "农业": ("农林牧渔",),
    "能源": ("煤炭","石油石化"),
    "化工": ("基础化工",),
    "金属": ("有色金属","钢铁"),
    "电子": ("电子",),
    "家电": ("家用电器",),
    "食品饮料": ("食品饮料",),
    "消费制造": ("纺织服饰","轻工制造","美容护理"),
    "医药": ("医药生物",),
    "公用环保": ("公用事业","环保"),
    "交通": ("交通运输",),
    "地产": ("房地产",),
    "商贸服务": ("商贸零售","社会服务"),
    "综合": ("综合",),
    "建筑建材": ("建筑材料","建筑装饰"),
    "电力设备": ("电力设备",),
    "军工": ("国防军工",),
    "信息传媒": ("计算机","传媒","通信"),
    "金融": ("银行","非银金融"),
    "汽车机械": ("汽车","机械设备"),
}


def intervals(payload):
    if sha256(payload).hexdigest()!=EXPECTED:
        raise ValueError("unexpected industry archive fingerprint")
    members = {}
    while payload:
        if payload[:4]!=b"PK\x03\x04" or struct.unpack_from("<H",payload,8)[0]!=8:
            raise ValueError("unexpected member")
        crc,size,rawsize,n,extra = struct.unpack_from("<IIIHH",payload,14)
        name = payload[30:30+n].decode()
        offset = 30+n+extra
        raw = zlib.decompress(payload[offset:offset+size],-15)
        if len(raw)!=rawsize or zlib.crc32(raw)!=crc or name in members:
            raise ValueError("damaged industry member")
        members[name] = raw
        payload = payload[offset+size:]
    labels = json.loads(members["cn_data/industry_names.json"])["names"]
    mapping = {name:group for group, names in GROUPS.items() for name in names}
    if set(labels.values())!=set(mapping) or len(labels)!=31:
        raise ValueError("unknown industry labels")
    parts = []
    for index, label in labels.items():
        data = pd.read_csv(BytesIO(members[f"cn_data/industry/{index}.txt"]),sep="\t",
                           names=["symbol","start","end"],parse_dates=["start","end"])
        parts.append(data.assign(industry=mapping[label],detail=label,industry_code=index))
    frame = pd.concat(parts,ignore_index=True)
    frame["code"] = frame.symbol.str[:6]
    frame = frame.sort_values(["code","start"])
    if (frame.isna().any().any() or not frame.symbol.str.fullmatch(r"(?:[03]\d{5}\.SZ|6\d{5}\.SH)").all()
            or frame.start.gt(frame.end).any() or frame.groupby("code").end.shift().ge(frame.start).any()):
        raise ValueError("invalid membership intervals")
    return frame


def snapshot(history, day):
    as_of = day - pd.Timedelta(days=1)
    if as_of>pd.Timestamp("2026-09-30"):
        raise ValueError("beyond historical industry archive")
    current = history[(history.start<=as_of)&(history.end>=as_of)]
    if current.empty or current.code.duplicated().any():
        raise ValueError("empty or ambiguous industry membership")
    # The end date must never be passed to the stock selection stage.
    return current[["code","industry","detail","industry_code"]].assign(
        available_date=day.as_unit("ns"),snapshot_date=as_of.as_unit("ns"))


def load_industry(fetch=False):
    target = ROOT/"qlib.zip.range"
    if fetch and not target.exists():
        ROOT.mkdir(exist_ok=True,parents=True)
        blob = subprocess.check_output(["curl.exe","-q","-fsSL","--retry","3","--max-time","30",
                                       "-r",SPAN,URL])
        intervals(blob)
        with target.open("xb") as f:
            f.write(blob)
    history = intervals(target.read_bytes())
    meta = dict(source=URL, span=SPAN, sha256=EXPECTED, intervals=len(history),
                codes=history.code.nunique(), last="2026-09-30")
    manifest = ROOT/"manifest.json"
    if fetch and not manifest.exists():
        with manifest.open("x") as f:
            json.dump(meta,f,indent=2)
    if json.loads(manifest.read_bytes())!=meta:
        raise ValueError("changed archive provenance")
    days = pd.date_range("2019-11-01","2026-10-01",freq="MS")
    return pd.concat([snapshot(history,day) for day in days],ignore_index=True)


def audit(data):
    """CSRC sector spot checks only. Never apply these labels to the study."""
    checks = {
        "2019-11-01":"bfecfaa7273084262f8838235f1e429d6127ac5f81921cf19a2ec95947f38c99",
        "2020-11-01":"a8e30115fc7904edec6779768e1336b0c1c813205f87a2365e05a04b36cc73dc",
        "2025-11-01":"47c839630f78b69b23d0590850c156c076ce9a23a5cf5a0305612fd026ccb1fa",
    }
    # BaoStock query_stock_industry(date=...) using SDK 0.9.4 row iteration.
    sectors = {"J":"金融","K":"地产","A":"农业","G":"交通","D":"公用环保"}
    records = []
    for day, fingerprint in checks.items():
        raw = (ROOT/f"{day}.csv").read_bytes()
        if sha256(raw).hexdigest()!=fingerprint:
            raise ValueError("changed industry comparison source")
        frame = pd.read_csv(BytesIO(raw),keep_default_na=False)
        if frame.updateDate.nunique()!=1 or frame.updateDate.iloc[0]>day:
            raise ValueError("undated CSRC comparison")
        frame["code"] = frame.code.str[-6:]
        frame["group"] = frame.industry.str[0].map(sectors)
        date = pd.Timestamp(day)
        members = data.loc[data.available_date.eq(date),["code","industry"]]
        pairs = members.merge(frame[["code","group"]].dropna(),on="code",validate="one_to_one")
        records.append((frame.updateDate.iloc[0],len(pairs),pairs.industry.eq(pairs.group).sum()))
    return pd.DataFrame(records,columns=["CSRC_date","matched","agree"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--audit",action="store_true")
    options=parser.parse_args()
    data=load_industry(options.fetch)
    if options.audit:
        print(audit(data).to_string(index=False))
    print(len(data),data.available_date.nunique(),data.industry.nunique(),data.code.nunique())

