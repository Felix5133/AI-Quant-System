"""Fixed-budget, expanding-window model comparisons on research data."""
import argparse
from datetime import datetime, timezone
import json
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .data import load, snapshot_path
from .factors import forward
from .research import digest, save
from .signals import features, signals
from .splits import purged_blocks
from .statistics import evaluate
from .validation import MONTHS, SYMBOLS, verify


def predictions(history, test):
    # Label t+2 to t+3. No prices from test can enter the training table.
    x = features(history)
    y = forward(history, 1)
    future = features(pd.concat([history, test])).loc[test.index]
    if future.isna().any().any():
        raise ValueError("incomplete evaluation features")
    diagnostics = []
    for indices in np.array_split(np.arange(len(history)), 4):
        train, valid = purged_blocks(len(history), int(indices[0]), int(indices[-1])+1, 1, 48)
        a, b = x.iloc[train].dropna(), x.iloc[valid].dropna()
        fit = LinearRegression().fit(a, y.loc[a.index])
        diagnostics.append(float(np.mean((fit.predict(b)-y.loc[b.index])**2)))
    train = x.iloc[:-27].dropna()
    label = y.loc[train.index]
    tree = dict(n_estimators=32, max_depth=3, learning_rate=.05, n_jobs=1, random_state=1729)
    models = {
        "linear": LinearRegression(),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "xgb": XGBRegressor(**tree, tree_method="hist"),
        "lgb": LGBMRegressor(**tree, num_leaves=8, deterministic=True,
                             force_col_wise=True, verbosity=-1)
    }
    targets = {}
    for name, model in models.items():
        fitted = model.fit(train, (label > 0).astype(int) if name == "logistic" else label)
        pred = fitted.predict(future)
        if not np.isfinite(pred).all():
            raise ValueError("invalid predictions")
        targets[name] = 2*pred-1 if name == "logistic" else np.sign(pred)
    targets["vote"] = np.sign(pd.DataFrame(signals(pd.concat([history, test])))
                               .drop(columns="buy_hold").loc[test.index].mean(axis=1))
    return pd.DataFrame(targets, index=test.index), dict(
        rows=len(train), last_label=str(history.index[-25]), linear_purged_mse=diagnostics)


def compare(parent):
    files = json.loads((parent / "complete.json").read_bytes())
    for name in ("snapshots.json", "returns.csv"):
        if digest(parent / name) != files[name]:
            raise ValueError("changed validation input")
    snapshots = json.loads((parent / "snapshots.json").read_bytes())
    baseline = pd.read_csv(parent / "returns.csv", index_col=0, parse_dates=True)
    root = Path("experiments") / uuid4().hex
    root.mkdir()
    print(root, flush=True)
    save(root / "request.json", dict(id=root.name, parent=parent.name, deploy=False,
         utc=datetime.now(timezone.utc).isoformat(),
         seed=1729, max_fits=48, max_events=120, mode="research_only",
         source={p.name: digest(p) for p in Path("quant").glob("*.py")},
         versions={k:version(k) for k in ["numpy","pandas","scipy","scikit-learn","lightgbm","xgboost"]}))
    rows, results = [], [baseline]
    try:
        for symbol in SYMBOLS:
            history, folds = [], []
            for month in MONTHS:
                args = symbol, "1h", month
                test = load(*args)
                key = f"{symbol}-{month}"
                if digest(snapshot_path(*args)) != snapshots[key]:
                    raise ValueError("snapshot drift")
                if history:
                    targets, checks = predictions(pd.concat(history), test)
                    save(root / f"{key}.json", checks)
                    monthly = {}
                    for name, case, ledger, orders, metrics in verify(test, targets):
                        if len(rows) >= 120:
                            raise RuntimeError("trial limit")
                        if case == "base":
                            monthly[f"{symbol}-{name}"] = ledger.returns
                            ledger.to_csv(root / f"{key}-{name}.csv")
                            save(root / f"{key}-{name}.json", metrics)
                        rows.append(dict(symbol=symbol, month=month, model=name, scenario=case,
                                         net_return=ledger.equity.iloc[-1]/test.open.iloc[0]-1,
                                         transaction_costs=ledger.transaction_costs.sum()))
                    folds.append(pd.DataFrame(monthly))
                history.append(test)
            results.append(pd.concat(folds))
        matrix = pd.concat(results, axis=1)
        stats = evaluate(matrix.to_numpy())
        stats["names"] = list(matrix.columns)
        save(root / "statistics.json", stats)
        matrix.to_csv(root / "returns.csv")
        pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)
        save(root / "complete.json", {p.name:digest(p) for p in root.iterdir()
                                      if p.name != "request.json"})
    except Exception as exc:
        save(root / "failed.json", dict(error=type(exc).__name__, completed=len(rows)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent", type=Path)
    compare(parser.parse_args().parent)
