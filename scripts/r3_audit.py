"""Read-only checks for two completed third-round runs. No strategy or replay imports."""
import argparse
import json
from math import floor, erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest
from quant.workflow import checked
from scripts.cn_industry import load_industry
from scripts.cn_quarter import load_quarter, load_seed
from scripts.r3_filings import load_filings
from scripts.r3_sector import load_sector


BANDS = ("100-200", "200-500")
RULES = "legacy sector cash timely retain peer double triple thin delay lag large".split()
PATHS = {b+"/"+r for b in BANDS for r in RULES}
PHASES = {"history": ("2020", "2025"), "seen": ("2026-01", "2026-09"),
          "new": ("2026-10", "2026-11")}
PAIRS = ["sector-legacy", "cash-sector", "timely-cash", "retain-timely",
         "retain-peer", "retain-pool"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, tolerance=1e-11):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=1e-12, equal_nan=False)


def inputs(run, replica):
    require(run.resolve() != replica.resolve(), "distinct run directories required")
    requests = []
    for directory in (run, replica):
        request = json.loads((directory/"request.json").read_bytes())
        require(request.pop("id") == directory.name and request["mode"] == "cn_third_fixed"
                and request["deploy"] is False, "invalid request")
        request.pop("utc")
        requests.append(request)
    manifest = json.loads((run/"complete.json").read_bytes())
    require(requests[0] == requests[1] and manifest == json.loads((replica/"complete.json").read_bytes()),
            "different requests or outputs")
    for directory in (run, replica):
        for name in manifest:
            checked(directory, name)
    plan = json.loads((run/"plan.json").read_bytes())
    require(plan["paths"] == len(PATHS) and plan["rules"] == RULES
            and plan["holdout"] is False and plan["live"] is False, "unexpected research plan")
    for path, sha in plan["inputs"].items():
        require(digest(Path(path)) == sha, f"input changed: {path}")
    market = Path("experiments")/requests[0]["parent"]
    require((market/"complete.json").as_posix() in plan["inputs"], "market not pinned")
    print("Identical artifacts", len(manifest), run.name, replica.name, flush=True)
    return market


def classifications(sample, label, history):
    dates = pd.DatetimeIndex(history.available_date.unique()).sort_values()
    pos = dates.searchsorted(sample.date, side="left")-1
    require((pos >= 0).all() and (sample[label+"_known"] == dates[pos]).all(),
            f"missing, stale or late {label} vintage")
    idx = pd.MultiIndex.from_arrays([sample.code, dates[pos]])
    current = history.set_index(["code", "available_date"]).loc[idx]
    require((current.snapshot_date <= dates[pos]).all()
            and current.industry.notna().all(), "invalid historical classification")
    np.testing.assert_array_equal(sample[label].to_numpy(), current.industry.to_numpy())


def quarters(sample, version, source):
    end = sample[version+"_report_date"]
    interim = ~end.dt.is_year_end
    require((sample.date-end).dt.days.between(1, 730).all(), "invalid reporting age")

    def read(codes, periods):
        data = source.loc[pd.MultiIndex.from_arrays([codes, periods])]
        known = data.available_date.to_numpy()
        if version in ("old", "slow"):
            cutoff = pd.to_datetime((periods.dt.year+1+periods.dt.is_year_end.astype(int)).astype(str)
                                    +periods.dt.month.map({3:"-04-30", 6:"-08-31", 9:"-10-31", 12:"-05-01"}))
            known = np.maximum(known, cutoff.to_numpy())
        return data[["profit", "cash", "book"]].to_numpy(), known

    amounts, known = read(sample.code, end)
    for date, sign in ((end[interim]-pd.offsets.YearEnd(), 1),
                       (end[interim]-pd.DateOffset(years=1), -1)):
        other, when = read(sample.code[interim], date)
        amounts[interim, :2] += sign*other[:, :2]
        known[interim] = np.maximum(known[interim], when)
    if version == "lag":
        known += np.timedelta64(31, "D")
    require((known < sample.date.to_numpy()).all() and (amounts[:, 2] > 0).all(), "premature filing")
    np.testing.assert_array_equal(known, sample[version+"_report_date_known"])
    close(amounts, sample[[version+"_"+c for c in ("profit", "cash", "book")]], .001)


def selection(sample, targets, ends, days):
    require(not sample.duplicated(["date", "code"]).any() and sample.valid.all()
            and (sample.end_date_known < sample.date).all(), "invalid sample")
    classifications(sample, "sw", load_industry())
    classifications(sample, "sector", load_sector())
    old = pd.concat([load_seed(), load_quarter()]).set_index(["code", "report_date"])
    quarters(sample, "old", old.assign(cash=old.report_shares*old.ocfps, book=old.report_shares*old.bps))
    source = load_filings().set_index(["code", "report_date"])
    for version in ("new", "slow", "lag"):
        quarters(sample, version, source)
    require(set(targets.strategy) == PATHS and not targets.duplicated(["strategy", "date", "code"]).any()
            and targets.weight.between(0, .05+1e-12, inclusive="right").all(), "bad target")
    delayed = days[days.get_indexer(ends[:-1])+1]
    for key, group in targets.groupby("strategy"):
        band, rule = key.split("/")
        dates = delayed if rule == "delay" else ends[:-1]
        require(dates.equals(pd.DatetimeIndex(group.date.unique())), "missing signal")
        picks = group.assign(date=group.date.map(dict(zip(dates, ends[:-1]))))
        label = "sw" if rule == "legacy" else "sector"
        universe = sample[sample.band == band]
        expected = universe.groupby(["date", label]).size()/universe.groupby("date").size()
        selected = picks.merge(universe[["date", "code", label]], how="left", validate="1:1")
        require(selected[label].notna().all(), "out-of-sample selection")
        weights = selected.groupby(["date", label]).weight.sum()
        close(weights.reindex(expected.index), expected)
        if rule in ("double", "triple", "thin", "delay", "large"):
            reference = targets[targets.strategy == band+"/retain"]
            cols = ["date", "code", "weight"]
            pd.testing.assert_frame_equal(picks[cols].reset_index(drop=True),
                                          reference[cols].reset_index(drop=True), check_exact=True)
    print("Stock months, quarterly versions, industry-neutral targets", len(sample), 4, len(targets), flush=True)


def charges(value, dates, sells, multiplier):
    return np.column_stack([np.maximum(5., value*.0003)*multiplier,
                            value*np.where(dates < "2022-04-29", .00002, .00001),
                            value*sells*np.where(dates < "2023-08-28", .001, .0005),
                            value*.0005*multiplier])


def check_orders(orders, targets):
    require(set(orders.strategy) == PATHS and orders.side.isin(["buy", "sell"]).all()
            and not orders.duplicated(["strategy", "date", "code"]).any()
            and (orders.quantity >= 0).all(), "invalid orders")
    for key, group in orders.groupby("strategy"):
        signals = pd.DatetimeIndex(targets.loc[targets.strategy == key, "date"].unique())
        pos = signals.searchsorted(group.date, side="left")-1
        require((pos >= 0).all() and (signals[pos] == group.signal_date).all(), "invalid fill timing")
    fields = ["commission", "transfer", "stamp", "impact"]
    filled = orders.quantity > 0
    require((orders.status.isin(["filled", "partial"]) == filled).all() and
            orders.loc[~filled, ["costs", "notional", *fields]].eq(0).all().all(), "unfilled cash flow")
    fills = orders[filled].copy()
    value = fills.price*fills.quantity
    require((value > 0).all(), "nonpositive notional")
    close(value, fills.notional)
    multiplier = fills.strategy.str.split("/").str[1].map({"double":2, "triple":3}).fillna(1)
    fees = charges(value, fills.date, fills.side.eq("sell"), multiplier)
    close(fees, fills[fields])
    close(fees.sum(axis=1), fills.costs)
    return fills


def reserves(panel, daily, fills):
    """Worst opening debit on realized purchases, before receiving sale proceeds."""
    buys = fills[fills.side == "buy"].join(panel[["pre_close"]], on=["date", "code"])
    require((buys.pre_close > 0).all(), "missing limit reference")
    wide = buys.code.str.startswith("68") | (buys.code.str.startswith("30") & buys.date.ge("2020-08-24"))
    high = np.floor(buys.pre_close*np.where(wide, 120, 110)+.50000001)/100
    require((buys.price < high).all(), "buy at upper limit")
    gross = buys.quantity * high
    multiplier = buys.strategy.str.split("/").str[1].map({"double":2, "triple":3}).fillna(1)
    purchases = gross+charges(gross, buys.date, False, multiplier).sum(axis=1)
    reserved = purchases.groupby([buys.strategy, buys.date]).sum()
    prior = daily.set_index(["strategy", "date"]).cash.groupby(level=0).shift()
    require((reserved <= prior.reindex(reserved.index)+1e-6).all(), "insufficient opening reserve")


def accounts(panel, daily, fills, days, all_marks=False):
    """Reconstruct all books from signed executions. Adjust fractional shares in cash."""
    require(set(daily.strategy) == PATHS and fills.date.isin(days).all(), "unknown book or date")
    index = panel.index
    codes = {c:i for i,c in enumerate(index.levels[1])}
    date_ids, name_ids = index.codes
    starts = date_ids.searchsorted(index.levels[0].get_indexer(days))
    opening, prices, ratios, tradable, gone, st = (
        panel[k].to_numpy() for k in ("open", "close", "factor", "tradable", "delisted", "st"))
    lookup = np.empty(len(codes), dtype=int)
    marks = []
    first = set(days[~days.to_period("M").duplicated()][1:])
    for key, ledger in daily.groupby("strategy"):
        require(days.equals(pd.DatetimeIndex(ledger.date)) and (ledger.cash >= 0).all(),
                "incomplete calendar or overdraft")
        changes = {}
        for row in fills[fills.strategy == key].itertuples():
            changes.setdefault(row.date, {})[codes[row.code]] = row
        prior = cash = 1e7 if key.endswith("/large") else 1e6
        levels, book = [], {}
        for day, start, stop in zip(days, starts, [*starts[1:], len(panel)]):
            lookup.fill(-1)
            lookup[name_ids[start:stop]] = np.arange(start, stop)
            trades = changes.get(day, {})
            outlay = volume = cost = loss = 0.
            available = cash
            for code in book.keys() | trades.keys():
                i = lookup[code]
                n, mark, factor, age = book.get(code, (0, 0., 1., 0))
                if i < 0 or not tradable[i] or gone[i]:
                    require(code not in trades, "untradeable fill")
                    if age >= 60 or (i >= 0 and gone[i]):
                        loss += n*mark
                        del book[code]
                    else:
                        book[code] = (n, mark, factor, age+1)
                    continue
                if n and factor != ratios[i]:
                    ratio = ratios[i]/factor
                    exact = n*ratio
                    n = floor(exact+1e-9)
                    cash += max(0., exact-n)*mark/ratio
                if code in trades:
                    fill = trades[code]
                    buy = fill.side == "buy"
                    require(fill.price == opening[i] and not (buy and st[i]), "invalid opening fill")
                    if buy:
                        outlay += fill.notional + fill.costs
                    volume += fill.notional
                    cost += fill.costs
                    cash += (-fill.notional if buy else fill.notional)-fill.costs
                    n += fill.quantity if buy else -fill.quantity
                    require(n >= 0, "negative inventory")
                if n:
                    book[code] = (n, prices[i], ratios[i], 0)
                else:
                    book.pop(code, None)
            require(outlay <= available+1e-6, "same-day sales funded buys")
            equity = cash+sum(n*p for n,p,_,_ in book.values())
            levels.append((equity, cash, cost, volume/prior, len(book),
                           sum(age > 0 for _,_,_,age in book.values()), loss))
            prior = equity
            if all_marks or (day in first and not key.endswith(("/legacy", "/delay"))):
                marks.extend((key, day, index.levels[1][c], n*p) for c,(n,p,_,_) in book.items())
        close(levels, ledger[["equity", "cash", "costs", "turnover", "positions", "stale", "writeoff"]], 1e-6)
        close(ledger.equity.pct_change().fillna(0), ledger.returns)
        close(ledger.equity/ledger.equity.cummax()-1, ledger.drawdown)
    return pd.DataFrame(marks, columns=["strategy", "first_close", "code", "value"])


def exposure(sample, marks, reported, days, ends):
    first = days[days.get_indexer(ends[:-1])+1]
    marks["signal"] = marks.first_close.map(dict(zip(first, ends[:-1])))
    marks["band"] = marks.strategy.str.split("/").str[0]
    snapshots = sample[["date", "sector_known"]].drop_duplicates().set_index("date")
    marks["available_date"] = marks.signal.map(snapshots.sector_known)
    marks = marks.merge(load_sector()[["available_date", "code", "industry"]], how="left", validate="m:1")
    marks["industry"] = marks.industry.fillna("unmapped")
    base = sample.groupby(["band", "date"], observed=True).sector.value_counts(normalize=True).unstack()
    actual = marks.groupby(["strategy", "signal", "industry"]).value.sum().unstack()
    require(len(reported) == len(actual)*2 and set(reported.stage) == {"target", "first_close"},
            "exposure row count")
    target = reported[reported.stage == "target"].set_index(["strategy", "signal"]).loc[actual.index]
    close(target[["max_gap", "total_gap"]], 0)
    rows = reported[reported.stage == "first_close"].set_index(["strategy", "signal"]).loc[actual.index]
    dates = actual.index.get_level_values("signal")
    require((rows.first_close == days[days.get_indexer(dates)+1]).all(), "late exposure report")
    index = pd.MultiIndex.from_arrays([actual.index.get_level_values("strategy").str.split("/").str[0], dates])
    benchmark = base.loc[index].set_axis(actual.index)
    gaps = actual.div(actual.sum(axis=1), axis=0).sub(benchmark, fill_value=0).abs()
    close(actual.count(axis=1), rows.groups)
    close(gaps.sum(axis=1)/2, rows.total_gap)
    close(gaps.max(axis=1), rows.max_gap)


def benchmark(panel, sample, ends, monthly):
    """Equal-weight gross benchmark. Look back at most 60 sessions for stale marks."""
    prices = (panel.close*panel.factor).where(panel.tradable).mask(panel.delisted, 0).unstack()
    levels = prices.to_numpy()
    stocks = prices.columns.get_indexer(sample.code)
    start = prices.index.get_indexer(sample.date)
    finish = prices.index.get_indexer(ends[1:])[ends[:-1].get_indexer(sample.date)]
    closing = levels[finish, stocks]
    for lag in range(1, 61):
        missing = np.isnan(closing) & (finish >= lag)
        if not missing.any():
            break
        closing[missing] = levels[finish[missing]-lag, stocks[missing]]
    returns = np.nan_to_num(closing)/levels[start, stocks]-1
    average = sample.assign(gain=returns).groupby(["date", "band"], observed=True).gain.mean().unstack()
    for band in BANDS:
        close(average.loc[ends[:-1], band], monthly[band+"/pool"])


def performance(daily, monthly, summary, stats, ends):
    require(len(summary) == len(PATHS)*3 and monthly.index.equals(ends[1:]) and len(monthly) == 83,
            "incomplete performance")
    results = summary.set_index(["band", "rule", "phase"])
    for key, frame in daily.groupby("strategy"):
        ledger = frame.set_index("date")
        close(monthly[key], ledger.equity.loc[ends].pct_change().iloc[1:])
        for phase, (start, stop) in PHASES.items():
            row = results.loc[(*key.split("/"), phase)]
            part = ledger.loc[start:stop]
            initial = ledger.equity.iloc[ledger.index.get_loc(part.index[0])-1]
            net = part.equity.iloc[-1]/initial-1
            close([row.net, row.drawdown, row.turnover, row.fees, row.cash, row.names],
                  [net, (part.equity/part.equity.cummax().clip(lower=initial)-1).min(),
                   part.turnover.sum(), part.costs.sum(), (part.cash/part.equity).mean(), part.positions.mean()])
            if phase == "history":
                close(row.annual, (1+net)**(1/6)-1)
            else:
                require(pd.isna(row.annual), "annualized short period")
    names = [b+"/"+p for b in BANDS for p in PAIRS]
    require(stats["names"] == names and stats["trials"] == len(names)
            and stats["observations"] == 72 and stats["hac_lags"] == 3, "wrong historical tests")
    history = monthly.loc["2020":"2025"]
    weights = np.maximum(0, 1-np.abs(np.subtract.outer(np.arange(72), np.arange(72)))/4)
    pvalues = []
    for i, name in enumerate(names):
        band, pair = name.split("/")
        lhs, rhs = pair.split("-")
        x = (history[band+"/"+lhs]-history[band+"/"+rhs]).to_numpy()
        centered = x-x.mean()
        se = sqrt(centered @ weights @ centered)/len(x)
        pvalues.append(erfc(abs(x.mean())/(sqrt(2)*se)))
        close(stats["means"][i], x.mean())
        close(stats["columns"][i]["hac_se"], se)
        close(stats["columns"][i]["hac_p"], pvalues[-1])
    ranks = np.argsort(pvalues)
    scale = 12*np.sum(1/np.arange(1, 13))
    adjusted = np.sort(pvalues)*scale/np.arange(1, 13)
    close([stats["columns"][i]["fdr_by"] for i in ranks],
          np.minimum.accumulate(adjusted[::-1])[::-1].clip(max=1))


def verify(run, replica):
    market = inputs(run, replica)
    panel = pd.read_parquet(checked(market, "market.parquet"))
    days = panel.index.unique("date")
    ends = days[~days.to_period("M").duplicated(keep="last")]
    sample = pd.read_parquet(run/"sample.parquet")
    targets = pd.read_parquet(run/"targets.parquet")
    selection(sample, targets, ends, days)
    orders = pd.read_parquet(run/"orders.parquet")
    fills = check_orders(orders, targets)
    daily = pd.read_parquet(run/"daily.parquet")
    reserves(panel, daily, fills)
    marks = accounts(panel, daily, fills, days)
    print("Orders, fills, daily accounts", len(orders), len(fills), len(daily), flush=True)
    reported = pd.read_csv(run/"exposure.csv", parse_dates=["signal", "first_close"])
    exposure(sample, marks, reported, days, ends)
    monthly = pd.read_csv(run/"monthly.csv", index_col=0, parse_dates=True)
    benchmark(panel, sample, ends, monthly)
    summary = pd.read_csv(run/"summary.csv")
    stats = json.loads((run/"statistics.json").read_bytes())
    performance(daily, monthly, summary, stats, ends)
    print("Exposure, summary, historical HAC/BY", len(reported), len(summary), len(stats["names"]))
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("replica", type=Path)
    args = parser.parse_args()
    verify(args.run, args.replica)
