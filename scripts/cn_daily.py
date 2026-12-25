"""Read-only study of CryUshio/ashare-market-base. Never use current names or listing flags."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path("data/ashare/daily")
URL = "https://hf-mirror.com/datasets/CryUshio/ashare-market-base/resolve/main/base/"
CHECKS = {
    "daily-complete.parquet": "2cb5bdafc18f7c690e1fdb1bcfcf4d342a6dbc73d5c42df64dd21e2ad5f4a363",
    "stock_basic.parquet": "01c7faf3660dd5cf696d428919e3ddcfaab597e3890fd40a7aeefcae2cee4036",
    "adj_factor.parquet": "021a6c8ae9f044881f8ff0f70bad4a3f6464f23d04fc3df7aadae55963ef08b8",
    "valuation.tail": "1d0d165b0241dff26772c918d98995d2fc5bdeba181c0a162b5feb091c65bc51",
}
ST_HASH = "2b42c1af1e9241da042e31820bd27f51e0bda203f7b196edf03ab9367e7306c8"
DAILY_BYTES, VAL_BYTES = 288733817, 315908654


def verify(path, expected):
    checksum = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024**2):
            checksum.update(chunk)
    if expected != checksum.hexdigest():
        raise ValueError(f"archive fingerprint mismatch: {path}")


def download(name, target, span=None):
    if not target.exists():
        cmd = ["curl", "-q", "-fsSL", "--retry", "3", "--max-time", "120"]
        if span:
            cmd += ["-r", f"{span[0]}-{span[1]-1}"]
        data = subprocess.check_output(cmd + [URL + name])
        if span and len(data) != span[1] - span[0]:
            raise ValueError("incorrect byte range")
        with target.open("xb") as stream:
            stream.write(data)
    return target


def fetch():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ["stock_basic.parquet", "adj_factor.parquet"]:
        download(name, ROOT / name)
    download("valuation.parquet", ROOT / "valuation.tail", (VAL_BYTES-102400, VAL_BYTES))
    dest = ROOT / "daily-complete.parquet"
    if not dest.exists():
        def part(start):
            return download("daily.parquet", ROOT / f"chunk-{start}",
                            (start, min(DAILY_BYTES, start + 5000000)))
        with ThreadPoolExecutor(4) as pool:
            chunks = list(pool.map(part, range(0, DAILY_BYTES, 5000000)))
        with dest.open("xb") as stream:
            for path in chunks:
                stream.write(path.read_bytes())


def valuation(fetch_missing):
    # Read only the primary keys and ST column chunks of each row group.
    tail = (ROOT / "valuation.tail").read_bytes()
    stream = BytesIO()
    stream.seek(VAL_BYTES - len(tail))
    stream.write(tail)
    checksum = sha256()
    meta = pq.ParquetFile(BytesIO(tail)).metadata
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        for k in (0, 6):
            col = group.column(k)
            start = col.dictionary_page_offset or col.data_page_offset
            end = start + col.total_compressed_size
            if k == 0:
                end += group.column(1).total_compressed_size
            path = ROOT / f"val-{i}-{k}"
            if fetch_missing:
                download("valuation.parquet", path, (start, end))
            data = path.read_bytes()
            checksum.update(data)
            stream.seek(start)
            stream.write(data)
    if checksum.hexdigest() != ST_HASH:
        raise ValueError("ST archive fingerprint mismatch")
    return pq.ParquetFile(stream)


def clean(prices, adjustments, listing):
    # Include older observations to seed the first in-window reference price.
    if prices.duplicated(["date", "code"]).any() or prices[["code","date"]].isna().any().any():
        raise ValueError("duplicate or missing key")
    prices = prices.sort_values("date")
    frame = pd.merge_asof(prices, adjustments.sort_values("date"), on="date", by="code")
    frame = frame.join(listing, on="code", validate="m:1")
    # Renamed tickers have older quotes but no adjustment history under that code.
    frame = frame.loc[frame.factor.notna() & (frame.date >= frame.ipo_date)
                      & (frame.out_date.isna() | (frame.date < frame.out_date))].copy()
    frame["date"] = frame.date.astype("datetime64[ns]")
    # Older prices come from a single precision feed. A shares quote in cents.
    frame[["open", "close"]] = frame[["open", "close"]].round(2)
    frame["suspended"] = ~(frame.amount.gt(0) & frame.volume.gt(0))
    frame["amount"] = frame.amount.where(~frame.suspended, 0.)
    frame["is_st"] = pd.array(frame.is_st, dtype="boolean").fillna(True).astype(bool)
    previous = (frame.close * frame.factor).groupby(frame.code).shift()
    frame["pre_close"] = previous / frame.factor
    frame = frame[frame.date.between("2017-01-01","2025-12-31")]
    checks = frame[["open", "close", "amount", "factor"]]
    if (not np.isfinite(checks).all().all() or checks.drop(columns="amount").le(0).any().any()
            or (frame.date.dt.weekday >= 5).any()):
        raise ValueError(f"invalid quotes {frame.loc[~(checks.gt(0) | checks.eq(0)).all(axis=1)].head()}")
    return frame.drop(columns="volume").sort_values(["date", "code"])


def prepare(fetch_missing=False):
    if fetch_missing:
        fetch()
    for file, expected in CHECKS.items():
        verify(ROOT / file, expected)
    raw = pq.ParquetFile(ROOT / "daily-complete.parquet")
    st = valuation(fetch_missing)
    actions = pd.read_parquet(ROOT / "adj_factor.parquet").rename(columns={
        "stock_code":"code", "back_factor":"factor", "ex_date":"date"})
    listing = pd.read_parquet(ROOT / "stock_basic.parquet",
                              columns=["stock_code","ipo_date","out_date"]).set_index("stock_code")
    listing = listing.apply(pd.to_datetime)
    if actions.duplicated(["code","date"]).any() or listing.ipo_date.isna().any():
        raise ValueError("ambiguous corporate action / unknown listing date")
    frames, carry = [], None
    for i in range(raw.num_row_groups):
        a = raw.read_row_group(i, columns=["date","stock_code","open","close","amount","volume"])
        b = st.read_row_group(i, columns=["date","stock_code","is_st"])
        if not a.select(["date","stock_code"]).equals(b.select(["date","stock_code"])):
            raise ValueError("ST keys do not match prices")
        data = a.append_column("is_st", b["is_st"]).to_pandas().rename(columns={"stock_code":"code"})
        if carry is not None:
            data = pd.concat([carry, data], ignore_index=True)
        if i + 1 < raw.num_row_groups:
            last = data.code == data.code.iloc[-1]
            carry = data[last]
            data = data[~last]
        if not data.code.isin(listing.index).all():
            raise ValueError("unmapped ticker")
        frames.append(clean(data, actions, listing))
        print("processed", i, len(frames[-1]), flush=True)
    manifest = dict(url=URL, raw=CHECKS, st_chunks=ST_HASH, years={})
    for year in range(2017, 2026):
        frame = pd.concat([df[df.date.dt.year == year] for df in frames], ignore_index=True)
        frame = frame.sort_values(["date","code"]).reset_index(drop=True)
        if frame.empty or frame.duplicated(["date","code"]).any():
            raise ValueError(year)
        path = ROOT / f"{year}.parquet"
        if not path.exists():
            with path.open("xb") as stream:
                frame.to_parquet(stream, index=False, compression="zstd")
        pd.testing.assert_frame_equal(pd.read_parquet(path), frame, check_exact=True)
        manifest["years"][str(year)] = sha256(path.read_bytes()).hexdigest()
        print(year, len(frame), frame.code.nunique(), frame.date.nunique(),
              frame.is_st.sum(), frame.suspended.sum(), flush=True)
    index = ROOT / "manifest.json"
    if not index.exists():
        with index.open("x") as stream:
            json.dump(manifest, stream, sort_keys=True, indent=2)
    if manifest != json.loads(index.read_bytes()):
        raise ValueError("changed manifest")


def load_year(year):
    path = ROOT / f"{year}.parquet"
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    if manifest["raw"] != CHECKS or manifest["st_chunks"] != ST_HASH:
        raise ValueError("unexpected snapshot")
    verify(path, manifest["years"][str(year)])
    return pd.read_parquet(path)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    prepare(parser.parse_args().fetch)


