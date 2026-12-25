"""Small-band entry fragmentation: fixed queue order and two robustness orders."""
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.r3_sector import load_sector
from scripts.r7_light import verify
from scripts.r7_prune import MARKET, ORIGINAL, R3, historical
from scripts.r9_cost import fees
from scripts.r10_minimum import classify
from scripts.r12_stress import FIRST, SECOND, annual_pairs, drift, membership
from scripts.r13_offline import replay
from scripts.r13_queue import Scheduler

BAND = "100-200"
KEYS = ["signal_date","code"]


def trace(scheduler, orders, book, cost):
    fields = ["date","code","pending","capacity","rounded","frozen","high","pre_status"]
    pre = pd.DataFrame(scheduler.rows, columns=fields)
    pre["date"] = pd.to_datetime(pre.date, format="%Y%m%d")
    buys = orders.loc[orders.side.eq("buy")].merge(pre, on=["date","code"], how="outer",
                                                  validate="1:1", indicator=True)
    if (not buys._merge.eq("both").all() or not buys.quantity.le(buys.frozen).all()
            or not buys.quantity.eq(buys.frozen).where(buys.quantity.gt(0), True).all()):
        raise ValueError("allocation mismatch")
    gross = buys.frozen*buys.high
    charge = cost*(np.maximum(gross*.0003,5.)+gross*.0005)
    transfer = gross*np.where(buys.date < "2022-04-29",.00002,.00001)
    buys["reserved"] = (gross+charge+transfer).where(gross.gt(0),0.)
    total = buys.groupby("date").reserved.sum()
    if not total.le(book.cash.shift().reindex(total.index)+1e-6).all():
        raise ValueError("insufficient prior cash")
    days = book.index
    buys["session"] = days.get_indexer(buys.date)-days.get_indexer(buys.signal_date)
    return buys.drop(columns="_merge")


def entries(added, buys, cost):
    index = pd.MultiIndex.from_tuples([(day, code) for day, names in added.items()
                                       for code in sorted(names)], names=KEYS)
    data = buys[buys.intent.eq("added")].sort_values("date")
    filled = data[data.quantity.gt(0)]
    grouped = filled.groupby(KEYS).agg(fills=("date","size"), value=("notional","sum"),
        commission=("commission","sum"), first=("session","min"), last=("session","max"),
        status=("status","last"))
    if not grouped.index.isin(index).all():
        raise ValueError("unexpected entry")
    result = grouped.reindex(index)
    result["attempts"] = data.groupby(KEYS).size().reindex(index,fill_value=0)
    result["fills"] = result.fills.fillna(0).astype(int)
    result["complete"] = result.status.eq("filled")
    result["split_extra"] = (result.commission-cost*np.maximum(5.,result.value*.0003)).fillna(0.)
    if (result.split_extra < -1e-7).any():
        raise ValueError("commission mismatch")
    first = data[data.session.eq(1)]
    normal = first[~first.pre_status.eq("st")]
    stats = dict(targets=len(index), no_order=int(result.attempts.eq(0).sum()),
        zero=int(result.fills.eq(0).sum()), split=int(result.fills.gt(1).sum()),
        entry_fills=int(result.fills.sum()), split_extra=result.split_extra.sum(),
        first_day=int(result["first"].eq(1).sum()), completed=int(result.complete.sum()),
        complete_by_two=int((result.complete & result["last"].le(2)).sum()),
        mean_finish=result.loc[result.complete,"last"].mean(),
        mean_first=result["first"].mean(), first_attempts=len(first),
        st=int(first.pre_status.eq("st").sum()),
        capacity_cut=int(normal.capacity.lt(normal.pending).sum()),
        lot_cut=int(normal.rounded.lt(normal.capacity).sum()),
        cash_cut=int(normal.frozen.lt(normal.rounded).sum()),
        auction_cut=int(normal.quantity.lt(normal.frozen).sum()))
    return result.reset_index(), stats


def run(dest):
    active = verify(FIRST,SECOND)[BAND]["active"]
    if tuple(active) != ORIGINAL[BAND]:
        raise ValueError("selection changed")
    paths = [p/"complete.json" for p in (FIRST,SECOND,R3,MARKET)]
    paths += [Path("scripts")/(name+".py") for name in
              "r3_sector r7_light r9_cost r10_minimum r11_buy r12_stress r13_offline r13_queue r13_study".split()]
    paths += [Path("docs/SPEC/CN_ROUND13.md"), Path("data/ashare/r3_sector/manifest.json")]
    save(dest/"plan.json",dict(inputs={str(p):digest(p) for p in paths}, deploy=False,
         holdout=False, costs=[1,2], seeds=[0,1,2], primary=0, participation=.001))
    model = BAND+"/"+"+".join(active)
    t = pd.read_parquet(checked(FIRST,"targets.parquet"))
    t = t[t.model.eq(model) & (t.date < "2025-12-01")]
    plan = {d:dict(zip(g.code,g.weight)) for d,g in t.groupby("date")}
    panel = pd.read_parquet(checked(MARKET,"market.parquet")).loc[:pd.Timestamp("2025-12-31")]
    panel = panel[panel.index.get_level_values("code").isin(t.code.unique())]
    panel.index = panel.index.remove_unused_levels()
    ref = pd.read_parquet(checked(FIRST,"daily.parquet"))
    logs = pd.read_parquet(checked(FIRST,"orders.parquet"))
    sample = pd.read_parquet(checked(R3,"sample.parquet"))
    sectors = membership(sample[sample.band.eq(BAND) & sample.date.isin(plan)], load_sector())
    if len(plan) != 72 or plan.keys() != sectors.keys():
        raise ValueError("missing signals")
    results, years = [], []
    tables = {key:[] for key in ("daily","orders","allocation","entries","exposure")}
    for cost in (1,2):
        for seed in (None,0,1,2):
            label = "base" if seed is None else f"queue{seed}"
            scheduler = Scheduler(plan, seed)
            book, orders = replay(panel, plan, scheduler, cost=cost)
            if seed is None:
                key = model+"/"+str(cost)
                prior = ref[ref.strategy.eq(key)].set_index("date").loc[:"2025"]
                expected = logs[logs.strategy.eq(key) & logs.date.dt.year.le(2025)]
                pd.testing.assert_frame_equal(book, prior[book.columns], check_exact=True, check_freq=False)
                pd.testing.assert_frame_equal(orders, expected[orders.columns].reset_index(drop=True),
                                              check_exact=True)
                base = book
            fees(orders,book,cost)
            orders["intent"] = classify(t,orders,book.index)
            buys = trace(scheduler,orders,book,cost)
            groups, stats = entries(scheduler.added,buys,cost)
            mix = drift(panel,book,orders,sectors)
            diff = (book.returns-base.returns).iloc[1:]
            results.append(dict(cost=cost, model=label, **stats, **historical(book),
                tracking=diff.std()*np.sqrt(len(diff)/6), cash=mix.cash_weight.mean(),
                gap=mix.gap.mean(), first_gap=mix[mix.session.eq(1)].gap.mean(),
                worst=mix.gap.max(), unknown=mix.unknown.max(), fills=int(orders.quantity.gt(0).sum())))
            years.append(annual_pairs(base,book).assign(cost=cost,model=label))
            for name, frame in zip(tables,[book.reset_index(), orders, buys, groups, mix]):
                tables[name].append(frame.assign(cost=cost, model=label))
            print(cost,label,"split",stats["split"],"complete",stats["completed"],
                  "first day",stats["first_day"],"fees",round(book.costs.sum(),2),flush=True)
    for name, frames in tables.items():
        pd.concat(frames,ignore_index=True).to_parquet(dest/(name+".parquet"),index=False)
    pd.DataFrame(results).to_csv(dest/"summary.csv",index=False)
    pd.concat(years).to_csv(dest/"annual.csv",index_label="year")


if __name__ == "__main__":
    with attempt(FIRST,"r13_study") as dest:
        run(dest)
