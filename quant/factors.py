"""Phase 2 exploratory time-series diagnostics, separate from execution."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from .audit import audit
from .data import load, snapshot_path
from .engine import run
from .research import digest, save
from .signals import features, signals


def forward(bars, steps):
    if steps < 1:
        raise ValueError("positive horizon required")
    return bars.open.shift(-2-steps) / bars.open.shift(-2) - 1


def groups(x, window):
    # Ties and coincident tercile boundaries stay in the middle group.
    history = x.shift(1).rolling(window)
    low, high = history.quantile(1/3), history.quantile(2/3)
    return pd.Series(np.select([x < low, x > high], [-1., 1.], 0.), index=x.index).where(
        x.notna() & low.notna() & high.notna())


def analyze(bars):
    f = features(bars)
    step = bars.index[1] - bars.index[0]
    rows = []
    for name, x in f.items():
        group = groups(x, pd.Timedelta(days=3) // step)
        for hours in (0.25, 1, 4, 24, 72, 168):
            horizon = pd.Timedelta(hours=hours)
            if horizon % step:
                continue
            y = forward(bars, horizon // step)
            pair = pd.concat([x, y], axis=1).dropna()
            varying = len(pair) >= 3 and pair.nunique().min() > 1
            means = y.groupby(group).mean()
            rows.append(dict(factor=name, hours=hours, n=len(pair),
                             coverage=x.notna().mean(),
                             ic=pair.corr().iloc[0, 1] if varying else None,
                             rank_ic=pair.rank().corr().iloc[0, 1] if varying else None,
                             low=means.get(-1), middle=means.get(0), high=means.get(1),
                             high_minus_low=means.get(1, np.nan)-means.get(-1, np.nan)))
    return pd.DataFrame(rows)


def evaluate(parent):
    audit(parent)
    root = Path("experiments") / uuid4().hex
    root.mkdir()
    print(root)
    save(root / "request.json", dict(parent=parent.name, id=root.name, budget=6,
         source={p.name: digest(p) for p in Path("quant").glob("*.py")}, mode="exploratory",
         group_budget=24, cost_stress_budget=30))
    diagnostics, models, grouped, stress = [], [], [], []
    try:
        report = pd.read_csv(parent / "report.csv")
        costs = json.loads((parent / "request.json").read_text())["costs"]
        for r in report[report.strategy == "buy_hold"].itertuples():
            key = f"{r.symbol}-{r.interval}"
            args = r.symbol, r.interval, r.month
            bars = load(*args)
            if digest(snapshot_path(*args)) != r.snapshot_sha256:
                raise ValueError("changed snapshot")
            diagnostics.append(analyze(bars).assign(market=key))
            factors = features(bars)
            factors.corr().to_csv(root / f"{key}-correlation.csv")
            window = pd.Timedelta(days=3) // (bars.index[1] - bars.index[0])
            for name, x in factors.items():
                target = groups(x, window).fillna(0)
                trades, stats = run(bars, target, **costs)
                trades.to_csv(root / f"{key}-{name}.csv")
                grouped.append(dict(market=key, factor=name, **stats))
            targets = pd.DataFrame(signals(bars))
            for name, signal in targets.items():
                _, shocked = run(bars, signal, **{k: 2*v for k, v in costs.items()})
                stress.append(dict(market=key, strategy=name, multiplier=2, **shocked))
                save(root / f"{key}-{name}-stress.json", stress[-1])
            vote = np.sign(targets.drop(columns="buy_hold").mean(axis=1))
            ledger, metrics = run(bars, vote, **costs)
            ledger.to_csv(root / f"{key}-vote.csv")
            models.append(dict(market=key, excess_vs_hold=metrics["total_return"]-r.total_return,
                               **metrics))
            save(root / f"{key}.json", models[-1])
        pd.concat(diagnostics).to_csv(root / "ic.csv", index=False)
        pd.DataFrame(models).to_csv(root / "vote.csv", index=False)
        pd.DataFrame(grouped).to_csv(root / "groups.csv", index=False)
        pd.DataFrame(stress).to_csv(root / "stress.csv", index=False)
        save(root / "complete.json", {p.name: digest(p) for p in root.glob("*.csv")})
    except Exception as exc:
        save(root / "failed.json", dict(error=type(exc).__name__, finished=len(models)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent", type=Path)
    evaluate(parser.parse_args().parent)
