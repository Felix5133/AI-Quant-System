"""Prepare and audit the historical universe independently of portfolio returns."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from scripts.ashare_indices import load_indices
from scripts.cn_cap_check import load_check
from scripts.cn_selection import bucket, features, score
from quant.research import digest

DATA = Path("data/ashare")


def boundary_audit(panel):
    root = DATA / "boundary"
    manifest = json.loads((root / "manifest.json").read_bytes())
    records = []
    for key, entry in manifest.items():
        file = root / (key + ".parquet")
        if digest(file) != entry["sha256"]:
            raise ValueError("changed quotes")
        other = pd.read_parquet(file, columns=["symbol", "time", "open", "close"])
        day = pd.Timestamp(key)
        if not other.time.eq(day).all():
            raise ValueError("wrong quote date")
        reference = other.set_index(other.symbol.str[:6])[["open", "close"]]
        left = panel.loc[day].query("tradable")
        pairs = left.join(reference, how="inner", rsuffix="_ref")
        records.append(dict(date=day, daily=len(left), other=len(reference), pairs=len(pairs),
                            open_diff=int((pairs.open - pairs.open_ref).abs().gt(.005).sum()),
                            close_diff=int((pairs.close - pairs.close_ref).abs().gt(.005).sum())))
    return pd.DataFrame(records)


def prepare(root):
    from scripts.cn_daily import load_year
    from scripts.cn_financial import load_financial, load_shares

    indices = load_indices()
    calendar = indices["000300"].loc["2018":"2025"].index
    months = calendar[~calendar.to_period("M").duplicated(keep="last")]
    months = months[months >= "2019-12-01"]
    signals = months[:-1]
    parts = []
    for year in range(2018, 2026):
        df = load_year(year)
        df["tradable"] = ~df.suspended
        parts.append(df.rename(columns={"is_st":"st"}).set_index(["date", "code"])[
            ["close", "open", "amount", "pre_close", "factor", "st", "tradable"]])
        print(year, len(df), flush=True)
    panel = pd.concat(parts).sort_index()
    del parts, df
    if not panel.index.is_unique or not panel.index.unique("date").equals(calendar):
        raise ValueError("daily panel calendar mismatch")
    from scripts.cn_gap import load_gap, repair
    from scripts.cn_rename import renamed
    stocks = pd.read_parquet(DATA / "daily/stock_basic.parquet")
    actions = pd.read_parquet(DATA / "daily/adj_factor.parquet")
    from scripts.cn_st import load_st
    gap, audit = repair(panel, load_gap()[0], actions, stocks, load_st())
    audit.groupby(["_merge", "price_diff", "st_diff"], observed=True).size().to_csv(root/"gap_audit.csv")
    audit[audit._merge.ne("both") | audit.price_diff | audit.st_diff].to_csv(root/"gap_conflicts.csv", index=False)
    gap.groupby(level="code").agg(observations=("close","size"), st=("st","sum")).to_csv(root/"gap.csv")
    fixed = renamed().rename(columns={"is_st":"st"})
    fixed["tradable"] = ~fixed.suspended
    panel = panel.drop(index="302132", level="code")
    panel = pd.concat([panel, gap, fixed.set_index(["date","code"])[panel.columns]]).sort_index()
    if not panel.index.is_unique or not panel.index.unique("date").equals(calendar):
        raise ValueError("repaired dates do not match calendar")
    if len(gap.index.unique("code")) < 184:
        raise ValueError("missing historical delistings")
    boundary_audit(panel).to_csv(root / "price_check.csv", index=False)
    exits = pd.to_datetime(stocks.set_index("stock_code").out_date).dropna()
    exits = exits[exits.between(calendar[0], calendar[-1])].drop("300114", errors="ignore")
    exit_days = calendar[calendar.searchsorted(exits)]
    death = pd.MultiIndex.from_arrays([exit_days, exits.index], names=panel.index.names)
    panel["delisted"] = False
    # Insert a non-trading row even if the last quote was many months ago.
    extra = death.difference(panel.index)
    if len(extra):
        blank = pd.DataFrame(index=extra, columns=panel.columns[:5], dtype=float)
        panel = pd.concat([panel, blank.assign(st=False, tradable=False, delisted=True)]).sort_index()
    panel.loc[death, "delisted"] = True
    panel.loc[death, "tradable"] = False
    prices = (panel.close * panel.factor).where(panel.tradable).unstack()
    amounts = panel.amount.where(panel.tradable).unstack()
    x = features(prices, amounts, signals)
    del amounts
    monthly = panel.loc[(signals, slice(None)), ["close", "tradable", "st"]].join(x).reset_index()
    financial = load_financial(all_reports=True).copy()
    floor = pd.to_datetime((financial.report_date.dt.year + 2).astype(str) + "-05-01")
    financial["available_date"] = financial.available_date.mask(financial.available_date < floor, floor)
    shares = load_shares()
    frame, pool = score(monthly, financial, shares)
    checks = frame.merge(load_check(), on=["code", "date"], how="left")
    checks = checks[checks.date.dt.month.eq(12)].copy()
    checks["relative_error"] = (checks.mv / checks.reference_mv - 1).abs()
    checks["same_band"] = checks.band.eq(bucket(checks.reference_mv))
    checks.loc[checks.band.notna(), ["code", "date", "mv", "reference_mv", "relative_error",
               "same_band", "close", "reference_price"]].to_parquet(root / "cap_check.parquet", index=False)
    frame["future_exit_audit"] = frame.code.isin(exits.index)
    frame.groupby("date").agg(quoted=("code","size"), has_shares=("shares","count"),
        financial=("report_date","count"), liquid=("liquid","sum"), eligible=("eligible","sum"),
        st=("st","sum")).to_csv(root / "coverage.csv")
    frame[frame.liquid].groupby(["date", "band", "future_exit_audit"], observed=True).agg(
        liquid=("code", "size"), eligible=("eligible", "sum")).to_csv(root / "exit_coverage.csv")
    pool.drop(columns="control").to_parquet(root / "universe.parquet", index=False)
    # Only after fixing the eligible pool, derive forward returns for diagnostics.
    marks = prices.ffill(limit=60).loc[months].copy()
    for code, date in exits.items():
        if code in marks:
            marks.loc[marks.index >= date, code] = 0
    labels = (marks.shift(-1).fillna(0) / marks.where(marks > 0) - 1).loc[signals]
    outcomes = labels.stack(future_stack=True).rename("forward")
    broad = frame.loc[frame.liquid, ["date","band","code","eligible"]].join(outcomes, on=["date","code"])
    if not np.isfinite(broad.forward).all():
        raise ValueError("missing month-end return")
    benchmarks = pd.DataFrame({k:v.close.loc[months].pct_change().iloc[1:].values
                               for k, v in indices.items()}, index=signals)
    for key, sample in [("broad", broad), ("pool", broad[broad.eligible])]:
        benchmark = sample.groupby(["date","band"], observed=True).forward.mean().unstack()
        benchmarks = benchmarks.join(benchmark.add_prefix(key + "_"))
    if benchmarks.isna().any().any():
        raise ValueError("empty comparison group")
    benchmarks.index = months[1:]
    benchmarks.to_csv(root / "benchmarks.csv")
    return panel.loc[signals[0]:], pool, signals, outcomes, benchmarks



