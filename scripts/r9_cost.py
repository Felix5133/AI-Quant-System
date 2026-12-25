"""Account for stress effects on unchanged R7 paths. No strategy selection."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.r7_light import verify
from scripts.r8_review import validate


def breakdown(base, stress, extra, capital=1_000_000):
    endpoints = np.array([base, base-extra, stress], dtype=float)
    if (not np.isfinite(endpoints).all() or min(endpoints) <= 0 or extra < 0
            or not np.isfinite(capital) or capital <= 0):
        raise ValueError("invalid attribution")
    normal, static, replay = (endpoints/capital)**(1/6)-1
    return dict(normal=normal, static=static, replay=replay,
                direct=static-normal, residual=replay-static)


def changed_days(a, b):
    def shares(frame):
        fills = frame.loc[frame.quantity > 0]
        return fills.set_index(["date", "code", "side"], verify_integrity=True).quantity
    left, right = shares(a).align(shares(b), fill_value=0)
    changed = left.ne(right).groupby(level="date").any()
    return int(changed.sum()), len(changed)


def fees(orders, ledger, multiple):
    fields = ["quantity", "notional", "commission", "impact", "transfer", "stamp", "costs"]
    values = orders[fields].to_numpy()
    if (not np.isfinite(values).all() or (values < 0).any()
            or not orders.date.isin(ledger.index).all()
            or not orders.side.isin(["buy", "sell"]).all()
            or not orders.quantity.gt(0).equals(orders.notional.gt(0))):
        raise ValueError("invalid orders")
    floor = (5-orders.notional*.0003).clip(lower=0).where(orders.quantity > 0, 0)
    expected = (orders.notional*.0003+floor)*multiple
    np.testing.assert_allclose(orders.commission, expected, rtol=0, atol=1e-8)
    np.testing.assert_allclose(orders.impact, orders.notional*.0005*multiple, rtol=0, atol=1e-8)
    extra = orders.commission + orders.impact
    np.testing.assert_allclose(orders.costs, extra+orders.transfer+orders.stamp, rtol=0, atol=1e-8)
    totals = orders.groupby("date").costs.sum().reindex(ledger.index, fill_value=0)
    np.testing.assert_allclose(ledger.costs, totals, rtol=0, atol=1e-7, equal_nan=False)
    daily = extra.groupby(orders.date).sum().reindex(ledger.index, fill_value=0)
    return floor, daily


def audit(decisions, daily, orders):
    validate(decisions)
    days = daily.pivot(index="date", columns="strategy", values="equity")
    if (not np.isfinite(days).all().all() or not np.isfinite(daily.cash).all()
            or not days.index.to_period("M").unique().equals(pd.period_range("2020-01", "2025-12", freq="M"))):
        raise ValueError("incomplete ledger")
    ledgers = daily.set_index("date").groupby("strategy")
    trades = orders.groupby("strategy")
    results = []
    for row in decisions.itertuples():
        key = row.band + "/" + row.active
        one, two = key+"/1", key+"/2"
        a, b = (ledgers.get_group(k).sort_index() for k in (one, two))
        x, y = (trades.get_group(k) for k in (one, two))
        floor, extra = fees(x, a, 1)
        fees(y, b, 2)
        changed, traded = changed_days(x, y)
        result = breakdown(a.equity.iloc[-1], b.equity.iloc[-1], extra.sum())
        np.testing.assert_allclose([result["normal"], result["replay"]],
                                   [row.annual, row.stress], rtol=0, atol=1e-10)
        results.append(dict(band=row.band, removed=row.removed, **result,
                            costs=a.costs.sum(), floor_extra=floor.sum(), floor_count=(floor>0).sum(),
                            fills=(x.quantity>0).sum(), double_increment=extra.sum(),
                            negative_cash_days=(a.cash-extra.cumsum() < -1e-6).sum(),
                            changed_days=changed, traded_days=traded))
    report = pd.DataFrame(results)
    for name in ["normal", "direct", "residual", "replay"]:
        report[name+"_gap_bp"] = 1e4*(report[name]-report.groupby("band")[name].transform("first"))
    np.testing.assert_allclose(report.normal_gap_bp+report.direct_gap_bp+report.residual_gap_bp,
                               report.replay_gap_bp, atol=1e-9, rtol=0)
    return report


def run(first, second, dest):
    verify(first, second)
    def history(filename):
        frame = pd.read_parquet(checked(first, filename))
        return frame.loc[frame.date.dt.year.between(2020, 2025)]
    report = audit(pd.read_csv(checked(first, "decisions.csv")),
                   history("daily.parquet"), history("orders.parquet"))
    report.to_csv(dest/"attribution.csv", index=False)
    print(report.to_string(index=False))
    files = [first/"complete.json", second/"complete.json", Path("scripts/r7_light.py"),
             Path("scripts/r8_review.py"), Path("scripts/r9_cost.py"), Path("docs/SPEC/CN_ROUND9.md")]
    save(dest/"source.json", dict(deploy=False, holdout=False, inputs={str(p):digest(p) for p in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    with attempt(args.first, "r9_cost") as folder:
        run(args.first, args.second, folder)
