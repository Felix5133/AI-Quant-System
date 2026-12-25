"""Fixed BTC/ETH hourly research cohort, ending before any reserved months."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .data import load


MONTHS = tuple(pd.period_range("2024-01", "2025-04", freq="M").astype(str))


def history(symbol, fetch=False):
    """Revalidate each pair of archives and its Parquet snapshot before joining."""
    def monthly(month):
        return load(symbol, "1h", month, fetch=fetch)

    with ThreadPoolExecutor(max_workers=4) as pool:
        frame = pd.concat(pool.map(monthly, MONTHS))
    expected = pd.date_range("2024-01-01", "2025-05-01", tz="UTC", freq="1h", inclusive="left")
    if not frame.index.equals(expected):
        raise ValueError("Incomplete or misaligned research history")
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for symbol in ("BTCUSDT", "ETHUSDT"):
        bars = history(symbol, args.fetch)
        print(symbol, len(bars), "bars,", bars.funding.count(), "funding events",
              bars.index[0], bars.index[-1], flush=True)
