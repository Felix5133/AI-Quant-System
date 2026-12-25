"""April research replay of strategy capital, not an exchange portfolio."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .portfolio import METHODS, allocate, attribution, regimes
from .risk import guard
from .validation import SYMBOLS
from .workflow import attempt, checked, digest, load, matrix, report, save, snapshot_path


def replay_weights(panel, target, start):
    """Apply hard limits before every return and account for drift between decisions."""
    scheduled = isinstance(target, pd.DataFrame)
    if scheduled and (not target.index.equals(panel.index) or not target.columns.equals(panel.columns)):
        raise ValueError("unaligned precommitted targets")
    equity = peak = day = 1.
    previous = np.zeros(panel.shape[1])
    weights, log = [], []
    daily_stop = False
    for i in range(start, len(panel)):
        now = panel.index[i]
        if now.hour == 0:
            day, daily_stop = equity, False
        # Risk history and allocation both leave one complete bar unused.
        history = panel.iloc[max(0,i-721):max(0,i-1)]
        proposed = target.iloc[i] if scheduled else target
        safe, state = guard(history, proposed, equity, peak, day)
        if "daily_loss" in state["reasons"]:
            daily_stop = True
        if daily_stop:
            safe[:] = 0.
            state.update(gross=0., var=0., cvar=0., annual_vol=0., stress=0.)
        if not safe.index.equals(panel.columns):
            raise ValueError("weight alignment failure")
        w = safe.to_numpy()
        if not np.isfinite(w).all() or w.min() < 0 or w.max() > .25000001 or w.sum() > .80000001:
            raise ValueError("unsafe allocation")
        # Additional 1 bp per unit transferred between sleeves. No duplicate fill charge.
        turnover = np.abs(w-previous).sum()
        values = w * (1+panel.iloc[i].to_numpy())
        if i == len(panel)-1:
            turnover += values.sum()
        fee = turnover * .0001
        net = values.sum() - w.sum() - fee
        if not np.isfinite(net) or net <= -1:
            raise ValueError("invalid equity")
        equity *= 1+net
        previous = values/(1+net)
        peak = max(peak, equity)
        weights.append(w.copy())
        log.append(dict(time=now, net=net, equity=equity, drawdown=equity/peak-1,
                        turnover=turnover, allocation_cost=fee,
                        **{**state, "reasons":"|".join(state["reasons"])}))
    return pd.DataFrame(log).set_index("time"), pd.DataFrame(weights, index=panel.index[start:],
                                                             columns=panel.columns)


def market_context(parent, index):
    fingerprints = json.loads(checked(parent, "snapshots.json").read_bytes())
    factors = {}
    for symbol in SYMBOLS:
        parts = []
        for month in ("2025-03","2025-04"):
            args = symbol, "1h", month
            parts.append(load(*args))
            if digest(snapshot_path(*args)) != fingerprints[f"{symbol}-{month}"]:
                raise ValueError("market snapshot changed")
        bars = pd.concat(parts)
        factors[symbol] = bars.close.pct_change().loc[index]
        factors[symbol+"-funding"] = bars.funding.fillna(0).loc[index]
        if symbol == "BTCUSDT":
            state = regimes(bars).loc[index]
    return pd.DataFrame(factors), state


def study(parent):
    with attempt(parent, "portfolio") as root, threadpool_limits(limits=1):
        panel = matrix(parent, "2025-03-01", 26)
        start = panel.index.get_loc("2025-04-01 00:00:00+00:00")
        train = panel.iloc[:start-1]
        factors, state = market_context(parent, panel.index[start:])
        state.to_csv(root / "regime.csv")
        train.corr().to_csv(root / "correlations.csv")
        results, diagnostics, regimes_table = {}, [], []
        for method in METHODS:
            target = allocate(train, method, cap=.25)
            variant = allocate(train.iloc[24:], method, cap=.25)
            ledger, weights = replay_weights(panel, target, start)
            ledger.to_csv(root / f"{method}-risk.csv")
            weights.to_csv(root / f"{method}-weights.csv")
            results[method] = ledger.net
            save(root / f"{method}.json", dict(target=target.to_dict(),
                 attribution=attribution(ledger.net, factors)))
            diagnostics.append(dict(method=method, net=ledger.equity.iloc[-1]-1,
                drawdown=ledger.drawdown.min(), mean_gross=ledger.gross.mean(),
                max_cvar=ledger.cvar.max(), max_stress=ledger.stress.max(),
                capital_turnover=ledger.turnover.sum(), allocation_cost=ledger.allocation_cost.sum(),
                zero_exposure_hours=int((ledger.gross==0).sum()),
                weight_change_l1=(variant-target).abs().sum()))
            for label, group in ledger.groupby(state):
                regimes_table.append(dict(method=method, regime=label, bars=len(group),
                                          mean_net_per_hour=group.net.mean()))
        report(root, pd.DataFrame(results))
        pd.DataFrame(diagnostics).to_csv(root / "summary.csv", index=False)
        pd.DataFrame(regimes_table).to_csv(root / "regime_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent", type=Path)
    study(parser.parse_args().parent)
