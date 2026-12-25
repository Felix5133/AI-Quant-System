"""Offline target generation and year sensitivity on frozen R7 experiments."""
import argparse
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.cn_relative import seats
from scripts.r7_light import columns, verify
from scripts.r7_prune import LOSS, ORIGINAL, R3, failures, plans, score


def fast_targets(x, signal):
    if (x.empty or not x.index.equals(signal.index) or not np.isfinite(signal).all()
            or x[["date", "sector", "code"]].isna().any().any()
            or x.duplicated(["date", "code"]).any()):
        raise ValueError("invalid panel")
    ordered = x[["date", "sector", "code"]].assign(signal=signal).sort_values(
        ["date", "sector", "signal", "code"], ascending=[True, True, False, True])
    result = {}
    previous = set()
    for day, rows in groupby(ordered.itertuples(index=False, name=None), itemgetter(0)):
        groups = {sector: [r[2] for r in group]
                  for sector, group in groupby(rows, itemgetter(1))}
        counts = pd.Series({s: len(codes) for s, codes in groups.items()})
        total = int(counts.sum())
        weights = {}
        for sector, n in seats(counts).items():
            codes = groups[sector]
            keep = [c for c in codes[:2*n] if c in previous]
            picks = (keep + [c for c in codes if c not in keep])[:n]
            weights.update(dict.fromkeys(picks, len(codes)/total/n))
        if max(weights.values()) > .050000001 or abs(sum(weights.values())-1) > 1e-10:
            raise ValueError("invalid weights")
        result[day] = weights
        previous = set(weights)
    return result


def validate(rows):
    for band in ORIGINAL:
        part = rows[rows.band == band]
        if part.empty or part.step.tolist() != list(range(len(part))) or part.iloc[0].removed != "none":
            raise ValueError("invalid sequence")
        for row in part.to_dict("records"):
            failures(row, row)  # Also checks finite metrics when no removal was tried.


def sensitivity(rows, book):
    validate(rows)
    hist = book.loc[book.date.dt.year.between(2020, 2025)]
    daily = hist.pivot(index="date", columns="strategy", values="returns")
    if (not np.isfinite(daily).all().all() or (daily <= -1).any().any()
            or not daily.index.to_period("M").unique().equals(pd.period_range("2020-01", "2025-12", freq="M"))):
        raise ValueError("invalid daily paths")
    years = (daily+1).groupby(daily.index.year).prod()
    out = []
    for band, group in rows.groupby("band"):
        for cost, field in [(1, "annual"), (2, "stress")]:
            for row in group.to_dict("records"):
                path = years[f"{band}/{row['active']}/{cost}"]
                annual = path.prod()**(1/6)-1
                if abs(annual-row[field]) > 1e-10:
                    raise ValueError("annual mismatch")
                if row["step"] == 0:
                    base = path
                    continue
                omitted = (path.prod()/path)**.2 - (base.prod()/base)**.2
                for year in years.index:
                    out.append(dict(band=band, removed=row["removed"], cost=cost, year=year,
                                    delta=path[year]-base[year], without=omitted[year],
                                    within=omitted[year] >= -LOSS[field]-1e-12))
    return pd.DataFrame(out)


def compare(x, active, expected, timed):
    times = {"legacy": [], "fast": []}
    for i in range(10 if timed else 1):
        for name in list(times)[::1 if i % 2 else -1]:
            start = perf_counter_ns()
            signal = score(x, active)
            result = (fast_targets(x, signal) if name == "fast"
                      else plans(x, signal.to_frame("score"))["score"])
            elapsed = (perf_counter_ns()-start)/1e6
            pairs = pd.DataFrame([(d, c, w) for d, g in result.items() for c, w in g.items()],
                                 columns=["date", "code", "weight"])
            pd.testing.assert_frame_equal(pairs, expected, check_exact=True)
            if i:
                times[name].append(elapsed)
    if timed:
        print("median ms", {k: median(v) for k, v in times.items()})
    return pairs, times


def run(first, second, dest, timed):
    selected = verify(first, second)
    rows = pd.read_csv(checked(first, "decisions.csv"))
    report = sensitivity(rows, pd.read_parquet(checked(first, "daily.parquet")))
    report.to_csv(dest/"years.csv", index=False)
    print(report.groupby(["band", "removed", "cost"]).without.agg(["min", "max"]))
    sample = checked(R3, "sample.parquet")
    targets = pd.read_parquet(checked(first, "targets.parquet"))
    records, timing = [], {}
    for band in ORIGINAL:
        active = selected[band]["active"]
        x = pd.read_parquet(sample, columns=columns(active), filters=[("band", "=", band)])
        key = band + "/" + "+".join(active)
        expected = targets.loc[targets.model == key, ["date", "code", "weight"]]
        pairs, timing[band] = compare(x, active, expected.reset_index(drop=True), timed)
        print(band, len(pairs), "targets match")
        records.append(pairs.assign(band=band))
    pd.concat(records, ignore_index=True).to_parquet(dest/"targets.parquet", index=False)
    if timed:
        save(dest/"timing.json", timing)
    files = [first/"complete.json", second/"complete.json", sample, Path("scripts/r7_light.py"),
             Path("scripts/r8_review.py"), Path("docs/SPEC/CN_ROUND8.md")]
    save(dest/"source.json", dict(deploy=False, holdout=False, inputs={str(p):digest(p) for p in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    with attempt(args.first, "r8_review") as folder:
        run(args.first, args.second, folder, args.time)
