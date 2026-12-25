"""Bounded, research-only workflow. No dynamic code loading or promotion."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

import numpy as np
import pandas as pd

from .data import load, snapshot_path
from .research import digest, save
from .statistics import evaluate
from .validation import MONTHS, SYMBOLS, verify


def reserve():
    # One atomic mkdir per batch. A failure or interruption consumes its slot.
    for slot in range(8):
        root = Path("experiments") / uuid5(NAMESPACE_URL, f"quant/2025-Q1-Apr/search/{slot}").hex
        try:
            root.mkdir(parents=True)
        except FileExistsError:
            continue
        return root
    raise RuntimeError("research family exhausted: 8 batches of 32 trials")


@contextmanager
def attempt(parent, mode):
    if mode == "search":
        root = reserve()
    else:
        root = Path("experiments") / uuid4().hex
        root.mkdir(parents=True)
    print(root, flush=True)
    try:
        save(root / "request.json", dict(id=root.name, parent=parent.name, mode=mode,
             deploy=False, utc=datetime.now(timezone.utc).isoformat(),
             source={p.name:digest(p) for p in Path("quant").glob("*.py")},
             versions={p:version(p) for p in ("numpy","scipy","pandas","scikit-learn","pyarrow")},
             max_trials=32 if mode == "search" else 0))
        yield root
        save(root / "complete.json", {p.name:digest(p) for p in root.iterdir()
                                      if p.name != "request.json"})
    except Exception as exc:
        save(root / "failed.json", dict(error=type(exc).__name__,
                                        trials=len(list(root.glob("trial-*.json")))))
        raise


def checked(root, name):
    manifest = json.loads((root / "complete.json").read_bytes())
    path = root / name
    if (root / "failed.json").exists() or digest(path) != manifest[name]:
        raise ValueError("incomplete or changed input")
    return path


def matrix(root, start, count):
    df = pd.read_csv(checked(root, "returns.csv"), index_col=0, parse_dates=True)
    expected = pd.date_range(start, "2025-05-01", tz="UTC", freq="1h", inclusive="left")
    if (not df.index.equals(expected) or df.shape[1] != count or
            not np.isfinite(df.to_numpy()).all() or (df <= -1).any().any()):
        raise ValueError("unexpected return matrix")
    return df


def report(root, df):
    stats = evaluate(df.to_numpy())
    stats.update(names=list(df), deployable=False)
    save(root / "statistics.json", stats)
    df.to_csv(root / "returns.csv")
    wealth = (1 + df).cumprod()
    summary = pd.DataFrame(dict(net=wealth.iloc[-1],
        drawdown=(wealth/wealth.cummax().clip(lower=1)-1).min()))
    summary["net"] -= 1
    summary.join(pd.DataFrame(stats["columns"], index=df.columns)).to_csv(root / "comparison.csv")


def export_rule(path, selected, history, bars, target):
    """Cross-check the fitted model in original feature units and emit reviewable code."""
    from .signals import features
    formula = selected["formula"]
    weights = formula["weights"]
    frame = features(pd.concat([history, bars])).loc[bars.index]
    threshold = float(selected["threshold_bps"])/10000
    score = float(formula["intercept"])
    expression = repr(score)
    for name, value in weights.items():
        score += frame[name] * float(value)
        expression += f" + ({float(value)!r} * row[{name!r}])"
    if not np.isfinite(score).all():
        raise ValueError("nonfinite factor score")
    np.testing.assert_array_equal(target, np.where(abs(score) > threshold, np.sign(score), 0))
    code = ('"""Offline review only. Input is one completed feature row."""\n'
            'from math import isfinite\n\n\ndef direction(row):\n'
            f'    score = {expression}\n'
            '    if not isfinite(score):\n        raise ValueError("invalid input")\n'
            f'    return int(score > {threshold!r}) - int(score < -{threshold!r})\n')
    compile(code, path.name, "exec")
    with path.open("x", encoding="utf8") as output:
        output.write(code)


def search(parent):
    from .optimize import optimize
    with attempt(parent, "search") as root:
        baseline = matrix(parent, "2025-02-01", 24)
        request = json.loads((parent / "request.json").read_bytes())
        if request["mode"] != "research_only" or request["deploy"] is not False:
            raise ValueError("expected offline model comparison")
        previous = request["parent"]
        if len(previous) != 32 or any(c not in "0123456789abcdef" for c in previous):
            raise ValueError("invalid experiment id")
        source = parent.parent / previous
        snapshots = json.loads(checked(source, "snapshots.json").read_bytes())
        pd.testing.assert_frame_equal(baseline.iloc[:, :14], matrix(source, "2025-02-01", 14))
        save(root / "snapshots.json", snapshots)
        scenarios = []
        combined = baseline.loc["2025-03-01":].copy()
        for symbol in SYMBOLS:
            blocks, samples = [], []
            for month in MONTHS:
                key = f"{symbol}-{month}"
                args = symbol, "1h", month
                bars = load(*args)
                if digest(snapshot_path(*args)) != snapshots[key]:
                    raise ValueError("snapshot drift")
                if len(blocks) >= 2:
                    trials = []

                    def record(row):
                        if len(trials) >= 8 or row["trial"] != len(trials)+1:
                            raise ValueError("trial budget or sequence")
                        save(root / f"trial-{key}-{row['trial']}.json", row)
                        trials.append(row)

                    target, selected = optimize(pd.concat(blocks), bars, record)
                    if len(trials) != 8:
                        raise ValueError("incomplete search")
                    save(root / f"{key}-selection.json", selected)
                    export_rule(root / f"{key}-rule.py", selected, pd.concat(blocks), bars, target)
                    for _, case, ledger, orders, metrics in verify(bars, target.to_frame("optimized")):
                        if case == "base":
                            samples.append(ledger.returns)
                            ledger.to_csv(root / f"{key}-ledger.csv")
                            save(root / f"{key}-metrics.json", metrics)
                        scenarios.append(dict(symbol=symbol, month=month, scenario=case,
                            net=ledger.equity.iloc[-1]/bars.open.iloc[0]-1,
                            turnover_cost=ledger.transaction_costs.sum(), fills=int((orders.filled_qty!=0).sum())))
                blocks.append(bars)
            combined[f"{symbol}-optimized"] = pd.concat(samples)
        report(root, combined)
        pd.DataFrame(scenarios).to_csv(root / "scenarios.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent", type=Path)
    search(parser.parse_args().parent)
