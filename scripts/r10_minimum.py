"""Attribute minimum commission on historical fills without changing the replay."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.r7_light import verify
from scripts.r7_prune import ORIGINAL
from scripts.r9_cost import fees


def classify(targets, orders, days):
    signals = days[~days.to_period("M").duplicated(keep="last")][:-1]
    if (targets.duplicated(["date", "code"]).any() or targets.code.isna().any()
            or not pd.DatetimeIndex(targets.date.unique()).sort_values().equals(signals)
            or not np.isfinite(targets.weight).all() or (targets.weight <= 0).any()):
        raise ValueError("invalid targets")
    np.testing.assert_allclose(targets.groupby("date").weight.sum(), 1., rtol=0, atol=1e-9)
    pos = signals.searchsorted(orders.date, side="left")-1
    if ((pos < 0).any() or not orders.date.isin(days).all()
            or not np.array_equal(signals[pos].to_numpy(), orders.signal_date.to_numpy())
            or orders.duplicated(["date", "code"]).any() or orders.code.isna().any()):
        raise ValueError("invalid execution sequence")
    selected = pd.MultiIndex.from_arrays([signals.get_indexer(targets.date), targets.code])
    current = pd.MultiIndex.from_arrays([pos, orders.code]).isin(selected)
    previous = pd.MultiIndex.from_arrays([pos-1, orders.code]).isin(selected)
    return np.where(current, np.where(previous, "retained", "added"), "exit")


def attribute(orders):
    fills = orders.loc[orders.quantity > 0].sort_values("date")
    if (not fills.status.isin(["partial", "filled"]).all()
            or fills.duplicated(["date", "code"]).any()):
        raise ValueError("invalid fills")
    groups = fills.groupby(["signal_date", "code", "side", "intent"]).agg(
        fills=("date", "nunique"), value=("notional", "sum"),
        commission=("commission", "sum"), last=("status", "last")).reset_index()
    groups["premium"] = groups.commission - groups.value*.0003
    groups["single_charge"] = (5-groups.value*.0003).clip(lower=0)
    groups["split_extra"] = groups.premium-groups.single_charge
    if (groups.split_extra < -1e-8).any():
        raise ValueError("negative split cost")
    groups["split_extra"] = groups.split_extra.mask(groups.split_extra.abs()<1e-9, 0.)
    groups["split"] = groups.fills > 1
    groups["single_complete"] = ~groups.split & groups["last"].eq("filled")
    groups["complete_premium"] = groups.premium.where(groups.single_complete, 0.)
    return groups


def run(first, second, dest):
    selected = verify(first, second)
    daily, orders, targets = (pd.read_parquet(checked(first, f"{name}.parquet"))
                              for name in ("daily", "orders", "targets"))
    results = []
    for band, original in ORIGINAL.items():
        if tuple(selected[band]["active"]) != original:
            raise ValueError("selection changed")
        model = band + "/" + "+".join(original)
        book = daily[daily.strategy.eq(model+"/1")].set_index("date").sort_index().loc[:"2025"]
        if (not book.index.is_unique or not book.index.to_period("M").unique().equals(
                pd.period_range("2019-12", "2025-12", freq="M"))):
            raise ValueError("incomplete ledger")
        t = targets[targets.model.eq(model) & (targets.date < book.index[-1])]
        x = orders[orders.strategy.eq(model+"/1") & orders.date.dt.year.between(2020, 2025)].copy()
        floor, _ = fees(x, book, 1)
        x["intent"] = classify(t, x, book.index)
        groups = attribute(x)
        np.testing.assert_allclose(groups.single_charge.sum()+groups.split_extra.sum(),
                                   floor.sum(), rtol=0, atol=1e-7)
        if groups.fills.sum() != (x.quantity > 0).sum():
            raise ValueError("unmatched fills")
        results.append(groups.assign(band=band))
    merged = pd.concat(results, ignore_index=True)
    metrics = ["fills", "split", "premium", "single_charge", "split_extra",
               "single_complete", "complete_premium"]
    summary = merged.groupby(["band", "intent"])[metrics].sum()
    print(summary.to_string())
    summary.to_csv(dest/"summary.csv")
    merged.to_csv(dest/"groups.csv", index=False)
    sources = [first/"complete.json", second/"complete.json", Path("scripts/r7_light.py"),
               Path("scripts/r9_cost.py"), Path("scripts/r10_minimum.py"), Path("docs/SPEC/CN_ROUND10.md")]
    save(dest/"source.json", dict(deploy=False, holdout=False, inputs={str(p):digest(p) for p in sources}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    with attempt(args.first, "r10_minimum") as folder:
        run(args.first, args.second, folder)
