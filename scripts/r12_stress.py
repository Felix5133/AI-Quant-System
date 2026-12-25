"""Frozen buy buffer under two cost paths, with daily invested sector weights."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.r3_sector import load_sector
from scripts.r7_light import verify
from scripts.r7_prune import MARKET, ORIGINAL, R3, historical, holdings, replay
from scripts.r11_buy import adjust, advance

ROOT = Path("experiments")
FIRST = ROOT/"0bf069780ace4190bbf28612a4fa79c2"
SECOND = ROOT/"3dc0851a848a43c2afc1b648714ba2ad"
TRIAL = ROOT/"e82174d63dc847ef85cb9d9d297af851"
REPEAT = ROOT/"597c9cbe500e4ddfb95277e30642da59"
REFERENCE = ROOT/"6603d99ef68242b0baa16b742bc75303"
BAND = "200-500"


def check_path(book, orders):
    if (not np.isfinite(book.to_numpy()).all() or (book.equity <= 0).any()
            or (book.cash < -1e-6).any() or not book.index.is_unique
            or not book.index.is_monotonic_increasing
            or orders.duplicated(["date", "code"]).any()
            or not orders.date.isin(book.index).all()
            or not orders.date.gt(orders.signal_date).all()
            or not np.isfinite(orders.quantity).all() or orders.quantity.lt(0).any()):
        raise ValueError("invalid ledger or orders")


def quotes(panel):
    return {r.Index:r for r in panel[["tradable","delisted","factor","close"]].itertuples()}


def stressed_targets(panel, original):
    plan, state = {}, {}
    previous = None
    for day, weights in original.items():
        revised = weights.copy()
        if previous is not None:
            book, orders = replay(panel.loc[:day], plan, cost=2)
            check_path(book, orders)
            days = book.index[book.index > previous]
            advance(state, days, quotes(panel.loc[days[0]:day]), orders, book)
            if len(state) != book.at[day,"positions"]:
                raise ValueError("signal inventory mismatch")
            for code in sorted(state.keys() & weights.keys()):
                n, _, price, stale = state[code]
                if not stale:
                    revised[code] = adjust(code, n, price, book.at[day,"equity"], weights[code])
        plan[day] = revised
        previous = day
    return plan


def membership(sample, sector):
    result = {}
    for day, rows in sample.groupby("date"):
        stamp = rows.sector_known.drop_duplicates().item()
        if not stamp < day:
            raise ValueError("late classification")
        snapshot = sector.loc[sector.available_date.eq(stamp)].set_index("code", verify_integrity=True)
        if rows.sector.isna().any() or not rows.code.map(snapshot.industry).eq(rows.sector).all():
            raise ValueError("classification mismatch")
        result[day] = (snapshot.industry.fillna("unmapped").to_dict(),
                       rows.sector.value_counts(normalize=True).to_dict())
    return result


def sector_gap(state, mapping, reference):
    values = {}
    for code, (shares, _, price, _) in state.items():
        key = mapping.get(code, "unmapped")
        values[key] = values.get(key, 0.) + shares*price
    total = sum(values.values())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("invalid invested value")
    gap = sum(abs(values.get(k, 0.)/total-reference.get(k, 0.))
              for k in sorted(values.keys() | reference.keys()))/2
    return gap, values.get("unmapped", 0.)/total


def drift(panel, book, orders, sectors):
    check_path(book, orders)
    holdings(panel, book, orders)
    state, records = {}, []
    by_date = dict(tuple(orders.groupby("date")))
    empty = orders.iloc[:0]
    for _, block in book.iloc[1:].groupby(book.index[1:].to_period("M")):
        signal = book.index[book.index.get_loc(block.index[0])-1]
        data = quotes(panel.loc[block.index[0]:block.index[-1]])
        for session, day in enumerate(block.index, 1):
            advance(state, [day], data, by_date.get(day, empty), book)
            if len(state) != book.at[day,"positions"]:
                raise ValueError("daily inventory mismatch")
            gap, unknown = sector_gap(state, *sectors[signal])
            records.append((day, signal, session, gap, unknown, book.at[day,"cash"]/book.at[day,"equity"]))
    return pd.DataFrame(records, columns=["date","signal","session","gap","unknown","cash_weight"])


def annual_pairs(base, trial):
    def annual(book):
        hist = book.loc["2020":"2025"]
        return (1+hist.returns).groupby(hist.index.year).prod(), hist.costs.groupby(hist.index.year).sum()
    a, x = annual(base)
    b, y = annual(trial)
    if not a.index.equals(pd.Index(range(2020,2026))) or not a.index.equals(b.index):
        raise ValueError("missing years")
    return pd.DataFrame(dict(delta_bp=(b-a)*1e4, fee_delta=y-x,
                             omit_bp=((b.prod()/b)**.2-(a.prod()/a)**.2)*1e4))


def run(dest):
    active = verify(FIRST, SECOND)[BAND]["active"]
    if tuple(active) != ORIGINAL[BAND] or digest(TRIAL/"complete.json") != digest(REPEAT/"complete.json"):
        raise ValueError("baseline mismatch")
    for path, sha in json.loads(checked(TRIAL,"plan.json").read_bytes())["inputs"].items():
        if digest(Path(path)) != sha:
            raise ValueError("changed input: "+path)
    files = [p/"complete.json" for p in (FIRST,SECOND,TRIAL,REPEAT,REFERENCE,R3,MARKET)]
    files += [Path("scripts/r12_stress.py"),Path("docs/SPEC/CN_ROUND12.md")]
    prior = json.loads(checked(R3,"plan.json").read_bytes())["inputs"]
    for path in ("scripts/r3_sector.py","data/ashare/r3_sector/manifest.json"):
        if digest(Path(path)) != prior[path]:
            raise ValueError("changed sector data")
    save(dest/"plan.json", dict(deploy=False, holdout=False, candidates=1, costs=[1,2],
                                inputs={str(p):digest(p) for p in files}))
    model = BAND + "/" + "+".join(active)
    targets = pd.read_parquet(checked(FIRST,"targets.parquet"))
    targets = targets[targets.model.eq(model) & (targets.date < "2025-12-01")]
    original = {d:dict(zip(g.code,g.weight)) for d,g in targets.groupby("date")}
    panel = pd.read_parquet(checked(MARKET,"market.parquet")).loc[:pd.Timestamp("2025-12-31")]
    panel = panel[panel.index.get_level_values("code").isin(targets.code.unique())]
    panel.index = panel.index.remove_unused_levels()
    ref = pd.read_parquet(checked(FIRST,"daily.parquet"))
    normal = pd.read_csv(checked(TRIAL,"targets.csv"), parse_dates=["date"],
                         dtype={"code":str}, float_precision="round_trip")
    pd.testing.assert_frame_equal(normal[["date","code","original"]].rename(columns={"original":"weight"}),
        targets[["date","code","weight"]].reset_index(drop=True), check_exact=True)
    sample = pd.read_parquet(checked(R3,"sample.parquet"))
    sectors = membership(sample[sample.band.eq(BAND) & sample.date.isin(original)], load_sector())
    if len(original) != 72 or sectors.keys() != original.keys():
        raise ValueError("missing signals")
    previous = pd.read_csv(checked(REFERENCE,"industry_daily.csv"), parse_dates=["date"])
    previous = previous[previous.strategy.eq(BAND+"/timely")].set_index("date").loc[:"2025"]
    reports, yearly, exposure = [], [], []
    for cost in (1,2):
        base, old = replay(panel, original, cost=cost)
        prior = ref[ref.strategy.eq(model+"/"+str(cost))].set_index("date").loc[:"2025"]
        pd.testing.assert_frame_equal(base, prior[base.columns], check_exact=True, check_freq=False)
        plan = ({d:dict(zip(g.code,g.weight)) for d,g in normal.groupby("date")}
                if cost == 1 else stressed_targets(panel, original))
        trial, new = replay(panel, plan, cost=cost)
        if cost == 1:
            for name, frame in [("daily",trial),("orders",new)]:
                pd.testing.assert_frame_equal(frame, pd.read_parquet(checked(TRIAL,name+".parquet")),
                                              check_exact=True, check_freq=False)
        else:
            trial.to_parquet(dest/"stress_daily.parquet")
            new.to_parquet(dest/"stress_orders.parquet")
            pd.DataFrame([(d,c,w) for d,g in plan.items() for c,w in g.items()],
                         columns=["date","code","weight"]).to_csv(dest/"stress_targets.csv",index=False)
        yearly.append(annual_pairs(base, trial).assign(cost=cost))
        for label, book, orders in [("base",base,old),("trial",trial,new)]:
            mix = drift(panel, book, orders, sectors)
            if label == "base" and cost == 1:
                pd.testing.assert_index_equal(pd.DatetimeIndex(mix.date), previous.index)
                np.testing.assert_allclose(mix.gap, previous.gap, rtol=0, atol=1e-12)
            exposure.append(mix.assign(cost=cost, model=label))
            diff = (book.returns-base.returns).iloc[1:]
            reports.append(dict(cost=cost, model=label, **historical(book),
                fills=int(orders.quantity.gt(0).sum()), tracking=diff.std()*np.sqrt(len(diff)/6),
                gap=mix.gap.mean(), first=mix[mix.session.eq(1)].gap.mean(),
                p95=mix.gap.quantile(.95), worst=mix.gap.max(),
                unknown_max=mix.unknown.max(), cash=mix.cash_weight.mean()))
            print(cost, label, len(mix), "sessions checked", flush=True)
    summary = pd.DataFrame(reports)
    print(summary.to_string(index=False))
    summary.to_csv(dest/"summary.csv", index=False)
    pd.concat(yearly).to_csv(dest/"annual.csv", index_label="year")
    pd.concat(exposure).to_csv(dest/"exposure.csv", index=False)


if __name__ == "__main__":
    with attempt(TRIAL, "r12_stress") as folder:
        run(folder)
