"""Independent month boundary quotes for auditing entry and signal prices."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from time import sleep
from urllib.request import urlopen
from pathlib import Path
import json
import pandas as pd
from scripts.ashare_indices import load_indices
from quant.research import digest, save

ROOT = Path("data/ashare/boundary")
URL = "https://www.modelscope.cn/datasets/qusong0627/LightGBM_Alpha300/resolve/master/1_kline_data/daily_unadjusted/dt={}/data.parquet"


def dates():
    idx = load_indices()["000300"].loc["2018":"2025"].index
    return idx[~idx.to_period("M").duplicated(keep="last") |
               ~idx.to_period("M").duplicated()]


def get(day):
    tag = day.strftime("%Y%m%d")
    path = ROOT / (tag + ".parquet")
    url = URL.format(tag)
    if not path.exists():
        for attempt in range(4):
            try:
                with urlopen(url, timeout=30) as response:
                    blob = response.read()
                prices = pd.read_parquet(BytesIO(blob))
                if not prices.time.eq(day).all() or not prices.symbol.is_unique or len(prices)<2000:
                    raise ValueError(tag)
                break
            except Exception:
                if attempt == 3:
                    raise
                sleep(2**attempt)
        with path.open("xb") as f:
            f.write(blob)
    print(tag, flush=True)
    return tag, dict(url=url, sha256=digest(path))


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        manifest = dict(pool.map(get, dates()))
    path = ROOT / "manifest.json"
    if not path.exists():
        save(path, manifest)
    if json.loads(path.read_bytes()) != manifest:
        raise ValueError("changed data")
