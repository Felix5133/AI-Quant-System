"""Independent SQL checks of reported results against underlying files."""
import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd

from .data import snapshot_path
from .research import digest


def audit(root):
    report = root / "report.csv"
    complete = json.loads((root / "complete.json").read_text())
    frame = pd.read_csv(report)
    if (complete != dict(count=30, sha256=digest(report)) or len(frame) != 30
            or frame.duplicated(["symbol", "interval", "strategy"]).any()):
        raise ValueError("invalid batch")
    with duckdb.connect() as db:
        for r in frame.itertuples():
            snap = snapshot_path(r.symbol, r.interval, r.month)
            ledger = root / f"{r.symbol}-{r.interval}-{r.strategy}.csv"
            if digest(snap) != r.snapshot_sha256 or digest(ledger) != r.ledger_sha256:
                raise ValueError("digest mismatch")
            count, unique, errors, net = db.execute("""
                WITH joined AS (
                    SELECT *, lag(position,1,0) OVER (ORDER BY open_time) AS prior,
                    lag(equity,1,open) OVER (ORDER BY open_time) AS capital,
                    lag(close,1,open) OVER (ORDER BY open_time) AS last_price,
                    lag(signal,2,0) OVER (ORDER BY open_time) AS target
                    FROM read_parquet(?) JOIN read_csv_auto(?) USING (open_time)
                )
                SELECT count(*), count(distinct open_time), count(*) FILTER (
                   WHERE target <> position OR abs(equity-capital-net_pnl)>1e-7
                   OR abs(net_pnl - prior*(open-last_price) - position*(close-open)
                     + prior*open*coalesce(funding,0)
                     + (abs(position-prior)*open+abs(terminal_delta)*close)*0.00075)>1e-7
                ), sum(net_pnl)/arg_min(open, open_time) FROM joined
            """, [str(snap), str(ledger)]).fetchone()
            if count != r.bars or unique != count or errors or abs(net-r.total_return)>1e-10:
                raise ValueError(ledger)
    print(f"DuckDB {duckdb.__version__}: verified {len(frame)} ledgers, {frame.bars.sum()} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
