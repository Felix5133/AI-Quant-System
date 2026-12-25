"""ST intervals from a pinned byte range in joshuaxql/qlib_data (Tushare)."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import zlib

import numpy as np
import pandas as pd

ROOT = Path("data/ashare/gap_hf")
URL = "https://hf-mirror.com/datasets/joshuaxql/qlib_data/resolve/main/cn_data.zip"
MEMBER = "cn_data/instruments/st.txt"
SHA = "00311e2dc7a49690da1aebe19bd0400df6b86575a088872de33bb3e66ff53dda"
SPAN = "876661273-876670285"


def load_st(fetch=False):
    source = ROOT / "st.zip.range"
    if fetch and not source.exists():
        payload = subprocess.check_output(["curl", "-q", "-fsSL", "--retry", "2",
                                           "--max-time", "30", "-r", SPAN, URL])
    else:
        payload = source.read_bytes()
    if sha256(payload).hexdigest() != SHA or payload[30:56] != MEMBER.encode():
        raise ValueError("ST archive changed")
    raw = zlib.decompress(payload[56:], -15)
    if zlib.crc32(raw) != int.from_bytes(payload[14:18], "little"):
        raise ValueError("bad ST member")
    intervals = pd.read_csv(BytesIO(raw), sep="\t", names=["symbol","start","end"],
                            parse_dates=["start","end"])
    intervals["code"] = intervals.symbol.str[:6]
    intervals = intervals.sort_values(["code","start"])
    if (intervals.empty or intervals.isna().any().any()
            or not intervals.symbol.str.fullmatch(r"\d{6}\.(SZ|SH)").all()
            or (intervals.start > intervals.end).any()
            or (intervals.groupby("code").end.shift() >= intervals.start).any()):
        raise ValueError("invalid ST interval")
    manifest = dict(url=URL, member=MEMBER, byte_range=SPAN, sha256=SHA, rows=len(intervals))
    index = ROOT / "manifest.json"
    if fetch:
        ROOT.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            with source.open("xb") as f:
                f.write(payload)
        if not index.exists():
            with index.open("x") as f:
                json.dump(manifest, f, indent=2)
    if json.loads(index.read_bytes()) != manifest:
        raise ValueError("ST provenance mismatch")
    return intervals[["code","start","end"]]


def st_flags(data):
    """Inclusive intervals. Only return the observed flag, never future boundary dates."""
    dates = data[["date","code"]].reset_index(drop=True)
    if (dates.isna().any().any() or not dates.code.str.fullmatch(r"\d{6}").all()
            or not dates.date.between("2010-01-04","2026-09-30").all()):
        raise ValueError("outside ST coverage")
    dates["position"] = np.arange(len(dates))
    frame = pd.merge_asof(dates.sort_values("date"), load_st().sort_values("start"),
                          by="code", left_on="date", right_on="start")
    flags = frame["date"].le(frame["end"])
    return pd.Series(flags.iloc[frame.position.argsort()].to_numpy(), index=data.index, name="is_st")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    st = load_st(parser.parse_args().fetch)
    print(len(st), st.code.nunique(), st.start.min(), st.end.max())
