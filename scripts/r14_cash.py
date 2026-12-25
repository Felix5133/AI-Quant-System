"""One offline post-rounding top-up experiment. No sale proceeds or auction inputs."""
import json
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd

from quant.research import digest, save
from quant.workflow import attempt, checked
from scripts.cn_execution import _round_lot
from scripts.r3_execution import _allocate, _reserve
from scripts.r3_sector import load_sector
from scripts.r7_light import verify
from scripts.r7_prune import MARKET, ORIGINAL, R3, historical
from scripts.r9_cost import fees
from scripts.r10_minimum import classify
from scripts.r12_stress import FIRST, SECOND, annual_pairs, drift, membership
from scripts.r13_audit import coverage
from scripts.r13_offline import replay
from scripts.r13_queue import added_sets, debit
from scripts.r13_study import BAND, entries, trace

PRIOR = Path("experiments/85fcdd4612cc480da394e1cb23a95799")


def affordable(code, high, current, cap, free, date, cost):
    if not 0 <= current <= cap or not np.isfinite([high,free]).all() or high <= 0 or free < 0:
        raise ValueError("invalid top-up")
    before = _reserve(current*high,date,cost) if current else 0.
    lo, hi = current, cap+1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if _reserve(mid*high,date,cost)-before <= free:
            lo = mid
        else:
            hi = mid
    qty = _round_lot(code,lo)
    if qty < current:
        raise ValueError("invalid prior lot")
    return qty, (_reserve(qty*high,date,cost)-before if qty else 0.)


class CashSchedule:
    def __init__(self, plan, enabled):
        self.added = added_sets(plan)
        self.enabled = enabled
        self.rows, self.audit = [], []
        self.signal, self.session = None, 0

    def freeze(self, instructions, budget, date, cost, signal, demand):
        if signal != self.signal:
            self.signal, self.session = signal, 0
        self.session += 1
        original = list(_allocate(instructions,budget,date,cost))
        free = budget-fsum(debit(r,date,cost) for r in original)
        if not np.isfinite(free) or free < -1e-6:
            raise ValueError("invalid prior reserve")
        sizes = {r[1]:r[4] for r in instructions}
        extra = {}
        if self.session <= 2 and free > 0:
            pool = [r for r in original if r[0] and r[1] in self.added.get(signal,())
                    and r[4] < sizes[r[1]]]
            for _,code,_,high,qty,_ in sorted(pool,key=lambda r: (-(sizes[r[1]]-r[4])*r[3],r[1])):
                new, amount = affordable(code,high,qty,sizes[code],free,date,cost)
                if new > qty:
                    self.audit.append((date,code,qty,new,free,amount))
                    free -= amount
                    if self.enabled:
                        extra[code] = new
        result = []
        for buy,code,low,high,qty,status in original:
            if buy:
                if code in extra:
                    qty,status = extra[code],""
                pending, amount = demand[code]
                cap = min(pending,int(amount*.001/high))
                if not 0 <= qty <= sizes[code] <= cap:
                    raise ValueError("capacity exceeded")
                self.rows.append((date,code,pending,cap,sizes[code],qty,high,status))
            result.append((buy,code,low,high,qty,status))
        if fsum(debit(r,date,cost) for r in result) > budget+1e-6:
            raise ValueError("opening budget exceeded")
        return result


def funding(book, orders, buys, signals):
    """Reconcile sources of each closing cash balance on the first two days."""
    sold = orders[orders.side.eq("sell")]
    by_day = pd.DataFrame({
        "reserved":buys.groupby("date").reserved.sum(),
        "rejected":buys[buys.quantity.eq(0)].groupby("date").reserved.sum(),
        "spent":(buys.notional+buys.costs).groupby(buys.date).sum(),
        "sale_net":(sold.notional-sold.costs).groupby(sold.date).sum(),
    }).reindex(book.index).fillna(0.)
    by_day["prior_cash"] = book.cash.shift()
    by_day["free"] = by_day.prior_cash-by_day.reserved
    by_day["released"] = by_day.reserved-by_day.rejected-by_day.spent
    by_day["closing"] = book.cash
    by_day["other"] = by_day.closing-by_day[["free","rejected","released","sale_net"]].sum(axis=1)
    if (by_day.iloc[1:][["free","released","other"]] < -1e-6).any().any():
        raise ValueError("unexplained cash deficit")
    frames = []
    for k in (1,2):
        pos = book.index.get_indexer(signals)
        if (pos < 0).any():
            raise ValueError("invalid signal calendar")
        frames.append(by_day.iloc[pos+k].assign(signal=signals, session=k, nav=book.equity.iloc[pos].values))
    return pd.concat(frames).reset_index()


def run(dest):
    if tuple(verify(FIRST,SECOND)[BAND]["active"]) != ORIGINAL[BAND]:
        raise ValueError("selection changed")
    for path,sha in json.loads(checked(PRIOR,"plan.json").read_bytes())["inputs"].items():
        if digest(Path(path)) != sha:
            raise ValueError("source changed: "+path)
    files = [PRIOR/"complete.json", Path("scripts/r14_cash.py"), Path("scripts/r13_audit.py"),
             Path("docs/SPEC/CN_ROUND14.md")]
    save(dest/"plan.json",dict(holdout=False,deploy=False,candidates=1,costs=[1,2],
         inputs={str(p):digest(p) for p in files}))
    key = BAND+"/"+"+".join(ORIGINAL[BAND])
    targets = pd.read_parquet(checked(FIRST,"targets.parquet"))
    t = targets[targets.model.eq(key) & (targets.date < "2025-12-01")]
    plan = {d:dict(zip(g.code,g.weight)) for d,g in t.groupby("date")}
    panel = pd.read_parquet(checked(MARKET,"market.parquet")).loc[:pd.Timestamp("2025-12-31")]
    panel = panel[panel.index.get_level_values("code").isin(t.code.unique())]
    panel.index = panel.index.remove_unused_levels()
    sample = pd.read_parquet(checked(R3,"sample.parquet"))
    sectors = membership(sample[sample.band.eq(BAND) & sample.date.isin(plan)],load_sector())
    if len(plan)!=72 or plan.keys()!=sectors.keys():
        raise ValueError("incomplete plan")
    tables = {k:[] for k in ("daily","orders","allocation","entries","exposure")}
    refs = {k:pd.read_parquet(checked(PRIOR,k+".parquet"),filters=[("model","=","base")])
            for k in tables}
    summary, yearly, flows, changes, amounts = [], [], [], [], []
    for cost in (1,2):
        for model in ("base","topup"):
            scheduler = CashSchedule(plan,model=="topup")
            book,orders = replay(panel,plan,scheduler,cost=cost)
            fees(orders,book,cost)
            orders["intent"] = classify(t,orders,book.index)
            buys = trace(scheduler,orders,book,cost)
            groups,stats = entries(scheduler.added,buys,cost)
            mix = drift(panel,book,orders,sectors)
            for name,frame in zip(tables,[book.reset_index(),orders,buys,groups,mix]):
                if model=="base":
                    ref = refs[name]
                    pd.testing.assert_frame_equal(frame.reset_index(drop=True),
                        ref.loc[ref.cost.eq(cost),frame.columns].reset_index(drop=True),check_exact=True)
                tables[name].append(frame.assign(cost=cost,model=model))
            if model=="base":
                base = book
            flow = funding(book,orders,buys,list(plan))
            flows.append(flow.assign(cost=cost,model=model))
            extra = pd.DataFrame(scheduler.audit, columns=["date","code","before","after","free","increment"])
            extra["date"] = pd.to_datetime(extra.date,format="%Y%m%d")
            extra = extra.merge(buys[["date","code","frozen","quantity","price","session"]],
                                on=["date","code"],validate="1:1",how="left")
            if not extra.frozen.eq(extra.before if model=="base" else extra.after).all():
                raise ValueError("unexpected order change")
            changes.append(extra.assign(cost=cost,model=model))
            cover = coverage(t,orders,book)
            amounts.append(cover.assign(cost=cost,model=model))
            yearly.append(annual_pairs(base,book).assign(cost=cost,model=model))
            diff = (book.returns-base.returns).iloc[1:]
            summary.append(dict(model=model,cost=cost,**stats,**historical(book),**cover.mean().to_dict(),
                gap=mix.gap.mean(),first_gap=mix[mix.session.eq(1)].gap.mean(),
                cash=mix.cash_weight.mean(),tracking=diff.std()*np.sqrt(len(diff)/6),
                fills=int(orders.quantity.gt(0).sum())))
            print(cost,model,"checked",len(mix),"sessions",flush=True)
    for name,frames in tables.items():
        pd.concat(frames,ignore_index=True).to_parquet(dest/(name+".parquet"),index=False)
    pd.DataFrame(summary).to_csv(dest/"summary.csv",index=False)
    pd.concat(yearly).to_csv(dest/"annual.csv",index_label="year")
    pd.concat(flows).to_csv(dest/"funding.csv",index=False)
    pd.concat(changes).to_csv(dest/"opportunities.csv",index=False)
    pd.concat(amounts).to_csv(dest/"coverage.csv")


if __name__ == "__main__":
    with attempt(PRIOR,"r14_cash") as root:
        run(root)
