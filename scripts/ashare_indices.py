"""CSI price indices via Tencent. Local dates and unadjusted day rows only.

All three 2015-03-27 raw high/low pairs are identical and contradict the
open/close. Preserve the original response, flag this in the manifest and
never expose high/low or simulate fills from these non-tradable indices.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import sleep
from urllib.request import urlopen

import numpy as np
import pandas as pd


ROOT = Path("data/ashare/index")
CODES = ("000300", "000905", "000852")
BASE = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param="
START, END = "2014-12-31", "2026-11-30"


def _normalize(rows):
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    df.index = pd.to_datetime(df.pop("date"), format="%Y-%m-%d")
    idx = df.index
    df = df.astype(float)
    if (not idx.is_unique or not idx.is_monotonic_increasing or (idx.weekday > 4).any()
            or not np.isfinite(df.to_numpy()).all() or (df <= 0).any().any()):
        raise ValueError("invalid index session or price")
    bad = df.high.lt(df[["open","close"]].max(axis=1)) | df.low.gt(df[["open","close"]].min(axis=1))
    issues = idx[bad].strftime("%Y-%m-%d").tolist()
    if any(day != "2015-03-27" for day in issues):
        raise ValueError("unexpected inconsistent high/low")
    return df[["open", "close", "volume"]], issues


def load_indices(fetch=False):
    """Re-parse every original response before returning cached price data."""
    result, sources, issues = {}, {}, {}
    for code in CODES:
        rows = []
        for year in range(2015, 2027, 2):
            start = START if year == 2015 else f"{year}-01-01"
            end = END if year == 2025 else f"{year+1}-12-31"
            url = f"{BASE}sh{code},day,{start},{end},600,qfq"
            path = ROOT / "raw" / f"sh{code}-{year}.json"
            missing = not path.exists() and fetch
            if missing:
                sleep(.6)
                with urlopen(url, timeout=30) as response:
                    payload = response.read()
            else:
                payload = path.read_bytes()
            raw = json.loads(payload)
            part = raw["data"][f"sh{code}"]["day"]
            if raw["code"] != 0 or not part or any(not start <= row[0] <= end for row in part):
                raise ValueError(f"unexpected response {path}")
            if missing:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(payload)
            sources[path.name] = dict(url=url, sha256=sha256(payload).hexdigest(), rows=len(part))
            rows.extend(part)
        df, issues[code] = _normalize(rows)
        if (len(df) != 2894 or df.index[0] != pd.Timestamp(START)
                or df.index[-1] != pd.Timestamp(END)
                or (result and not result[CODES[0]].index.equals(df.index))):
            raise ValueError(f"incomplete or mismatched calendar {code}")
        result[code] = df
    metadata = dict(start=START, end=END, return_type="price", sources=sources,
                    excluded_high_low_anomalies=issues)
    manifest = ROOT / "manifest.json"
    if not manifest.exists():
        with manifest.open("x", encoding="utf8") as f:
            json.dump(metadata, f, sort_keys=True, indent=2)
    if json.loads(manifest.read_bytes()) != metadata:
        raise ValueError("index archive fingerprint mismatch")
    for code, df in result.items():
        path = ROOT / f"{code}.parquet"
        if not path.exists():
            with path.open("xb") as stream:
                df.to_parquet(stream, engine="pyarrow")
        pd.testing.assert_frame_equal(pd.read_parquet(path), df, check_exact=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    for code, table in load_indices(parser.parse_args().fetch).items():
        print(code, len(table), table.index.min().date(), table.index.max().date())
