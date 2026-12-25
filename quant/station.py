"""Continuous historical paper rehearsal. No exchange or strategy deployment."""
from pathlib import Path

import numpy as np
import pandas as pd

from .data import snapshot_path
from .history import MONTHS, history
from .signals import signals
from .workflow import SYMBOLS, attempt, digest, save


def fingerprints():
    return {f"{s}-{m}":digest(snapshot_path(s, "1h", m)) for s in SYMBOLS for m in MONTHS}


def reconcile(bars, ledger, orders):
    """Price/position cash-flow verification independent of the book."""
    if not ledger.index.equals(bars.index) or not np.isfinite(ledger.drop(columns="risk_state").to_numpy()).all():
        raise ValueError("invalid book timeline")
    position = ledger.position
    prior = position.shift(fill_value=0)
    gross = prior*(bars.open-bars.close.shift(fill_value=bars.open.iloc[0])) + position*(bars.close-bars.open)
    funding = prior*bars.open*bars.funding.fillna(0)
    np.testing.assert_allclose(ledger.funding_cost, funding, atol=1e-8)
    np.testing.assert_allclose(ledger.gross_pnl, gross, atol=1e-8)
    np.testing.assert_allclose(ledger.equity, 10000+(gross-funding-ledger.transaction_costs).cumsum(),
                               rtol=0, atol=1e-6)
    np.testing.assert_allclose((1+ledger.returns).cumprod()*10000,ledger.equity,rtol=0,atol=1e-6)
    fills = orders[orders.filled_qty.abs()>0]
    signed = fills.groupby("fill_time").filled_qty.sum().reindex(ledger.index, fill_value=0.)
    np.testing.assert_allclose(signed.cumsum(), position, atol=1e-10)
    if not ((fills.signal_time <= fills.submit_time) & (fills.submit_time <= fills.arrival_time)
            & (fills.arrival_time <= fills.fill_time)).all():
        raise ValueError("invalid order sequence")
    np.testing.assert_allclose((fills.fill_price*fills.filled_qty.abs()).sum()*.00075,
                               ledger.transaction_costs.sum(),atol=1e-7)


def station():
    from .paper import replay
    with attempt(Path("historical-benchmarks"), "paper_rehearsal") as root:
        results, months = [], []
        for symbol in SYMBOLS:
            bars = history(symbol)
            targets = signals(bars)
            for label, rule, limit in (("hold","buy_hold",None), ("trend","trend_following",None),
                                       ("trend_ioc","trend_following",bars.close)):
                # Fixed diagnostic controls only. No research candidate can enter here.
                key = f"{symbol}-{label}"
                ledger, orders = replay(bars, targets[rule], symbol, limit=limit)
                reconcile(bars, ledger, orders)
                ledger.to_csv(root / f"{key}-ledger.csv")
                orders.to_csv(root / f"{key}-orders.csv", index=False)
                rolling = ledger.returns.rolling(168)
                weekly = rolling.mean()/rolling.std().replace(0,np.nan)*np.sqrt(168)
                weekly.to_csv(root / f"{key}-rolling.csv")
                months.append((1+ledger.returns).groupby(ledger.index.strftime("%Y-%m")).prod().rename(key)-1)
                results.append(dict(benchmark=key, hours=len(ledger), net=ledger.equity.iloc[-1]/10000-1,
                    drawdown=ledger.drawdown.min(), ending_position=ledger.position.iloc[-1],
                    blocked_hours=int(ledger.risk_state.ne("").sum()),
                    friction=ledger.transaction_costs.sum(), funding=ledger.funding_cost.sum(),
                    fills=int((orders.filled_qty.abs()>0).sum()), rejected=int((orders.status=="REJECTED").sum()),
                    partial=int((orders.status=="PARTIALLY_FILLED").sum())))
        pd.DataFrame(results).to_csv(root / "summary.csv",index=False)
        pd.concat(months,axis=1).to_csv(root / "monthly.csv")
        save(root / "snapshots.json", fingerprints())
        save(root / "status.json", dict(mode="historical_benchmarks", deploy=False, live=False,
                                         continuous_hours=len(bars), passed=len(results)))
    return root


if __name__ == "__main__":
    station()
