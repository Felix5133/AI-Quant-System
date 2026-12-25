"""Run a bounded research batch with a new append-only directory per attempt."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow

from .data import load, snapshot_path
from .engine import run
from .signals import signals


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)


def batch(month, fetch=False):
    root = Path("experiments") / uuid4().hex
    root.mkdir(parents=True)
    print(root, flush=True)
    costs = dict(fee_bps=5, spread_bps=1, slippage_bps=2)
    save(root / "request.json", dict(id=root.name, utc=datetime.now(timezone.utc).isoformat(),
         month=month, mode="research_only", costs=costs, budget=30,
         versions=[platform.python_version(), np.__version__, pd.__version__, pyarrow.__version__],
         code={p.name: digest(p) for p in Path("quant").glob("*.py")}))
    rows = []
    task = "load"
    try:
        for symbol in ("BTCUSDT", "ETHUSDT"):
            for interval in ("1h", "15m", "4h"):
                task = f"{symbol}-{interval}"
                bars = load(symbol, interval, month, fetch)
                fingerprint = digest(snapshot_path(symbol, interval, month))
                targets = signals(bars)
                for name in ["buy_hold", *sorted(set(targets) - {"buy_hold"})]:
                    task = f"{symbol}-{interval}-{name}"
                    if len(rows) >= 30:
                        raise RuntimeError("trial budget exhausted")
                    ledger, metrics = run(bars, targets[name], **costs)
                    if name == "buy_hold":
                        benchmark = metrics["total_return"]
                    path = root / (task + ".csv")
                    ledger.to_csv(path, lineterminator="\n")
                    row = dict(symbol=symbol, interval=interval, strategy=name, month=month,
                               bars=len(bars), snapshot_sha256=fingerprint, ledger_sha256=digest(path),
                               excess_vs_hold=metrics["total_return"] - benchmark, **metrics)
                    save(root / (task + ".json"), row)
                    rows.append(row)
        pd.DataFrame(rows).to_csv(root / "report.csv", index=False, lineterminator="\n")
        save(root / "complete.json", dict(count=len(rows), sha256=digest(root / "report.csv")))
    except Exception as exc:
        save(root / "failed.json", dict(task=task, error=type(exc).__name__, finished=len(rows)))
        raise
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", default="2025-01")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    batch(args.month, args.fetch)
