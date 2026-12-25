"""Binance USD-M monthly snapshots. Rows are available only at bar end."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd


ROOT = Path("data")
BASE = "https://data.binance.vision/data/futures/um/monthly"
FREQ = {"15m": "15min", "1h": "1h", "4h": "4h"}
OHLCV = ["open", "high", "low", "close", "volume"]


def snapshot_path(symbol, interval, month):
    if symbol not in ("BTCUSDT", "ETHUSDT") or interval not in FREQ:
        raise ValueError("Unsupported contract or bar interval")
    if not re.fullmatch(r"20[0-9]{2}-(0[1-9]|1[012])", month):
        raise ValueError("Expected YYYY-MM")
    return ROOT / "processed" / f"{symbol}-{interval}-{month}.parquet"


def _read_url(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code < 500:
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def _archive(symbol, kind, month, fetch):
    prefix = f"fundingRate/{symbol}" if kind == "fundingRate" else f"klines/{symbol}/{kind}"
    name = f"{symbol}-{kind}-{month}.zip"
    path = ROOT / "raw" / name
    checksum = path.with_suffix(".zip.CHECKSUM")
    url = f"{BASE}/{prefix}/{name}"
    if fetch and not checksum.exists():
        expected = _read_url(url + ".CHECKSUM")
        if not re.fullmatch(rb"[a-f0-9]{64}\s+" + re.escape(name.encode()), expected.strip()):
            raise ValueError(f"Invalid checksum for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with checksum.open("xb") as out:
            out.write(expected)
    digest = checksum.read_text(encoding="ascii").split()[0]
    download = fetch and not path.exists()
    raw = _read_url(url) if download else path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA256 mismatch for {name}")
    if download:
        with path.open("xb") as out:
            out.write(raw)
    return pd.read_csv(BytesIO(raw), compression="zip")


def _normalize(bars, rates, interval, month):
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin()
    freq = FREQ[interval]
    expected = pd.date_range(start, end, freq=freq, inclusive="left")
    opened = pd.DatetimeIndex(pd.to_datetime(bars.open_time, unit="ms", utc=True))
    closed = pd.DatetimeIndex(pd.to_datetime(bars.close_time, unit="ms", utc=True))
    if not opened.equals(expected) or not closed.equals(expected + pd.Timedelta(freq) - pd.Timedelta("1ms")):
        raise ValueError("Missing, duplicate, unordered or misaligned bars")
    df = bars[OHLCV].astype(float)
    df.index = opened
    if (not np.isfinite(df.to_numpy()).all() or (df.volume < 0).any()
            or (df.low <= 0).any() or (df.low > df[["open", "close"]].min(axis=1)).any()
            or (df.high < df[["open", "close"]].max(axis=1)).any()):
        raise ValueError("Invalid OHLCV")

    # BTC and ETH phase-one samples use an eight-hour funding schedule.
    times = pd.DatetimeIndex(pd.to_datetime(rates.calc_time, unit="ms", utc=True))
    schedule = pd.date_range(start, end, freq="8h", inclusive="left")
    if (not rates.funding_interval_hours.eq(8).all() or not times.floor(freq).equals(schedule)
            or not np.isfinite(rates.last_funding_rate).all()):
        raise ValueError("Missing, invalid or unsupported funding schedule")
    df["funding"] = pd.Series(rates.last_funding_rate.to_numpy(), index=schedule)
    return df


def load(symbol, interval, month, fetch=False):
    """Verify raw inputs and refuse to overwrite a conflicting snapshot."""
    path = snapshot_path(symbol, interval, month)
    bars = _archive(symbol, interval, month, fetch)
    rates = _archive(symbol, "fundingRate", month, fetch)
    df = _normalize(bars, rates, interval, month)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            df.to_parquet(out, engine="pyarrow")
    snapshot = pd.read_parquet(path, engine="pyarrow")
    if not snapshot.equals(df) or snapshot.index.name != "open_time":
        raise ValueError(f"Snapshot mismatch: {path}")
    return snapshot
