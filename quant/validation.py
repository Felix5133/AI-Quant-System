"""Fixed Phase 3 research cohort. No holdout access or promotion path."""
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
from uuid import uuid4

import numpy as np
import pandas as pd

from .data import load, snapshot_path
from .engine import run
from .events import replay
from .research import digest, save
from .signals import signals
from .statistics import evaluate

MONTHS = ("2025-01", "2025-02", "2025-03", "2025-04")
SYMBOLS = ("BTCUSDT", "ETHUSDT")
SCENARIOS = {
    "base": {}, "double_cost": dict(fee_bps=10, spread_bps=2, slippage_bps=4),
    "late": dict(delay_bars=3), "thin": dict(participation=0.0001)
}


def candidates(history, test):
    """At a monthly boundary, rank only completed training returns."""
    bars = pd.concat([history, test])
    targets = pd.DataFrame(signals(bars))
    choices = {}
    previous = history.index[-1].strftime("%Y-%m")
    for mode in ("rolling", "expanding"):
        sample = history.loc[previous] if mode == "rolling" else history
        sample = sample.iloc[:-24]
        scores = {}
        for name in targets:
            _, stats = run(sample, targets.loc[sample.index, name])
            scores[name] = stats["sharpe"]
        eligible = {k: v for k, v in scores.items() if v is not None}
        choices[mode] = dict(selected=max(eligible, key=eligible.get), scores=scores,
                             train_end=str(sample.index[-1]))
    out = targets.loc[test.index].copy()
    for mode, info in choices.items():
        out[mode] = out[info["selected"]]
    return out, choices


def verify(bars, targets):
    for name, signal in targets.items():
        reference, metrics = run(bars, signal)
        for case, params in SCENARIOS.items():
            ledger, orders = replay(bars, signal, **params)
            if case == "base":
                pd.testing.assert_frame_equal(reference, ledger, check_dtype=False,
                                              atol=1e-8, rtol=1e-10)
            yield name, case, ledger, orders, metrics


def study():
    root = Path("experiments") / uuid4().hex
    root.mkdir(parents=True)
    print(root, flush=True)
    save(root / "request.json", dict(id=root.name, mode="walk_forward_research", deploy=False,
         utc=datetime.now(timezone.utc).isoformat(),
         versions={k:version(k) for k in ["numpy","pandas","pyarrow"]},
         months=MONTHS, symbols=SYMBOLS, scenarios=SCENARIOS, event_budget=168,
         source={p.name: digest(p) for p in Path("quant").glob("*.py")}))
    rows, samples, snapshots = [], {}, {}
    try:
        for symbol in SYMBOLS:
            blocks = []
            for month in MONTHS:
                args = symbol, "1h", month
                test = load(*args)
                snapshots[f"{symbol}-{month}"] = digest(snapshot_path(*args))
                if blocks:
                    history = pd.concat(blocks)
                    targets, choices = candidates(history, test)
                    key = f"{symbol}-{month}"
                    save(root / f"{key}-selection.json", choices)
                    monthly = {}
                    for name, case, ledger, orders, metrics in verify(test, targets):
                        if len(rows) >= 168:
                            raise RuntimeError("budget exceeded")
                        if case == "base":
                            monthly[f"{symbol}-{name}"] = ledger.returns
                            save(root / f"{key}-{name}.json", metrics)
                        orders.to_csv(root / f"{key}-{name}-{case}.csv", index=False)
                        rows.append(dict(symbol=symbol, month=month, strategy=name, scenario=case,
                            net_return=ledger.equity.iloc[-1]/test.open.iloc[0]-1,
                            price_return=ledger.gross_pnl.sum()/test.open.iloc[0],
                            funding_return=-ledger.funding_cost.sum()/test.open.iloc[0],
                            friction_return=-ledger.transaction_costs.sum()/test.open.iloc[0],
                            mean_position=ledger.position.mean(),
                            max_drawdown=ledger.drawdown.min(), costs=ledger.transaction_costs.sum(),
                            partial=int((orders.status=="PARTIALLY_FILLED").sum())))
                    samples.setdefault(symbol, []).append(pd.DataFrame(monthly))
                blocks.append(test)
        returns = pd.concat([pd.concat(samples[s]) for s in SYMBOLS], axis=1)
        if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
            raise ValueError("unordered validation series")
        stats = evaluate(returns.to_numpy())
        stats["names"] = list(returns.columns)
        save(root / "statistics.json", stats)
        returns.to_csv(root / "returns.csv")
        pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)
        save(root / "snapshots.json", snapshots)
        save(root / "complete.json", {p.name: digest(p) for p in root.iterdir()
                                      if p.name != "request.json"})
    except Exception as exc:
        save(root / "failed.json", dict(error=type(exc).__name__, completed=len(rows)))
        raise
    return root


if __name__ == "__main__":
    study()
