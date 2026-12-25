"""Restore the missing May 2021 onward quotes of historical A-share listings."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import time
import pandas as pd
from quant.research import digest, save

ROOT = Path("data/ashare/gap")
BASE = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param="
SPANS = [("2021-05-17","2023-08-31"), ("2023-09-01","2025-12-31")]


def archived(task, fetch):
    symbol, start, end = task
    url = f"{BASE}{symbol},day,{start},{end},640,"
    path = ROOT / f"{symbol}-{start}.json"
    if fetch and not path.exists():
        for attempt in range(4):
            time.sleep(.25 * 2**attempt)
            try:
                payload = subprocess.check_output(["curl.exe","-q","-fsSL","--max-time","25",url])
                if json.loads(payload)["code"] != 0:
                    raise ValueError("provider error")
                with path.open("xb") as stream:
                    stream.write(payload)
                break
            except (ValueError,subprocess.CalledProcessError):
                if attempt==3:
                    print("failed", symbol,start,flush=True)
                    return None
    r = json.loads(path.read_bytes())
    if r["code"] != 0:
        raise ValueError(symbol)
    data = r["data"] or {}
    rows = data.get(symbol,{}).get("day",[])
    return path.name, dict(url=url, sha256=digest(path), count=len(rows)), [
        [symbol[2:],*row[:6]] for row in rows]


def load_gap(fetch=False):
    stocks = pd.read_parquet(ROOT.parent / "daily/stock_basic.parquet")
    tasks = [(r.exchange+r.stock_code,a,b) for r in stocks.itertuples()
             for a,b in SPANS if r.out_date and str(r.out_date)>a and str(r.ipo_date)<=b]
    if fetch:
        ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as workers:
        batch = list(workers.map(lambda x: archived(x,fetch), tasks))
    if None in batch:
        raise ValueError("incomplete gap quotes")
    manifest = {name:item for name,item,_ in batch}
    path = ROOT/"manifest.json"
    if fetch and not path.exists():
        save(path,manifest)
    if json.loads(path.read_bytes()) != manifest:
        raise ValueError("changed quotes")
    rows = [row for _,_,lines in batch for row in lines]
    df = pd.DataFrame(rows, columns=["code","date","open","close","high","low","lots"])
    df.date = pd.to_datetime(df.date)
    df[df.columns[2:]] = df.iloc[:,2:].astype(float)
    return df, manifest


def repair(panel, data, actions, stocks, broker):
    """Add only absent historical rows, preserving primary prices on overlap."""
    from scripts.cn_gap_hf import st_flags
    if (data.duplicated(["code","date"]).any() or
            (data.high < data[["open","close"]].max(axis=1)).any() or
            (data.low > data[["open","close"]].min(axis=1)).any() or
            not data[["open","close","lots","high","low"]].gt(0).all().all()):
        raise ValueError("invalid supplementary quotes")
    data = data.loc[data.code.ne("300114")].copy()
    bounds = stocks.set_index("stock_code")
    listed = pd.to_datetime(data.code.map(bounds.ipo_date))
    end = pd.to_datetime(data.code.map(bounds.out_date))
    data = data[(data.date >= listed) & (data.date < end)].copy()
    # Use actual turnover, suspension and ex-rights reference from the second
    # source. Audit the unadjusted open and close against Tencent independently.
    broker = broker[(broker.date >= "2021-05-17") & ~broker.suspended &
                    broker.code.ne("300114")].copy()
    broker = broker[broker.date < pd.to_datetime(broker.code.map(bounds.out_date))]
    broker = broker[broker.date >= pd.to_datetime(broker.code.map(bounds.ipo_date))]
    check = data.merge(broker, on=["date","code"], suffixes=("_tx",""), how="outer",
                       indicator=True, validate="one_to_one")
    check["price_diff"] = (check.open_tx - check.open).abs().gt(.005) | (
        check.close_tx - check.close).abs().gt(.005)
    check["st_diff"] = check._merge.eq("both") & st_flags(check).ne(check.is_st)
    data = broker.rename(columns={"is_st":"st"}).assign(tradable=True)
    if not data[["amount", "open", "close"]].gt(0).all().all():
        raise ValueError("invalid second source")
    actions = actions.rename(columns={"stock_code":"code", "ex_date":"date","back_factor":"factor"})
    actions["date"] = actions.date.astype("datetime64[ns]")
    data = pd.merge_asof(data.sort_values("date"), actions.sort_values("date"), by="code", on="date")
    if not data.factor.gt(0).all():
        raise ValueError("missing adjustment in gap")
    data = data.sort_values(["code","date"])
    data = data.set_index(["date","code"])[panel.columns]
    rows = data[~data.index.isin(panel.index)].sort_index()
    # Do not splice only selected days into an existing daily series.
    recent = panel.loc["2021-05-17":].index.unique("code")
    if rows.index.unique("code").isin(recent).any():
        raise ValueError("ambiguous overlap with primary")
    audit = check[["code","date","_merge","price_diff","st_diff"]]
    return rows, audit


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    data, meta = load_gap(parser.parse_args().fetch)
    print(len(data), data.code.nunique(), data.date.min(), data.date.max())
    print([name for name,m in meta.items() if not m["count"]])

