"""Independent December cap checks only. No forward labels or vendor factors."""
import argparse
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import time
import pandas as pd
from scripts.ashare_indices import load_indices
from quant.research import digest, save
import json

ROOT = Path("data/ashare/cap_check")
URL = "https://www.modelscope.cn/datasets/qusong0627/LightGBM_Alpha300/resolve/master/5_technical_derived/valuation/dt={}/data.parquet"


def load_check(fetch=False):
    calendar = load_indices()["000300"].loc["2018":"2025"]
    results, manifest = [], {}
    for date in calendar.groupby(calendar.index.year).tail(1).index:
        label = date.strftime("%Y%m%d")
        path = ROOT / (label + ".parquet")
        url = URL.format(label)
        if fetch and not path.exists():
            ROOT.mkdir(parents=True, exist_ok=True)
            for n in range(3):
                try:
                    with urlopen(url, timeout=40) as f:
                        payload = f.read()
                    pd.read_parquet(BytesIO(payload), columns=["total_mv"])
                    break
                except Exception:
                    if n == 2:
                        raise
                    time.sleep(2**n)
            with path.open("xb") as stream:
                stream.write(payload)
        table = pd.read_parquet(path, columns=["symbol", "time", "total_mv", "close"])
        if table.empty or not table.time.eq(date).all() or not table.symbol.is_unique:
            raise ValueError(label)
        manifest[label] = dict(sha256=digest(path), url=url)
        results.append(table.assign(code=table.symbol.str[:6]))
    index = ROOT / "manifest.json"
    if fetch and not index.exists():
        save(index, manifest)
    if json.loads(index.read_bytes()) != manifest:
        raise ValueError("cap snapshot changed")
    return pd.concat(results, ignore_index=True).rename(
        columns={"time":"date", "total_mv":"reference_mv", "close":"reference_price"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    print(load_check(parser.parse_args().fetch).groupby("date").size())
