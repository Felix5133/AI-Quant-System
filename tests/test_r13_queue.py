import inspect

import pandas as pd
import pytest

from scripts import r3_execution, r13_offline
from scripts.r13_queue import Scheduler, debit
from scripts.r13_study import entries
from scripts.r13_audit import coverage


def test_only_offline_allocation_and_recording_differ_from_frozen_replay():
    text = inspect.getsource(r13_offline.replay)
    text = text.replace("targets, scheduler, capital", "targets, capital")
    text = text.replace("        demand = {}\n", "")
    text = text.replace("            if buy:\n                demand[code] = p.pending, p.amount\n", "")
    text = text.replace("scheduler.freeze(instructions, budget, date, cost, signal, demand)",
                        "list(_allocate(instructions,budget,date,cost))")
    assert text == inspect.getsource(r3_execution.replay)


DAY = pd.Timestamp("2020-01-31")
DATE = 20200203


def allocate(rows, seed, cash, cost=1):
    scheduler = Scheduler({DAY-pd.Timedelta(days=31):{"A":.1}, DAY:dict.fromkeys("ABC",.1)},seed)
    return scheduler.freeze(rows, cash, DATE, cost, DAY, {r[1]:(r[4], 1e9) for r in rows})


@pytest.mark.parametrize("cost",[1,2])
def test_reallocation_preserves_sells_retained_buys_and_opening_reserve(cost):
    rows = [(True,c,9.,11.,1000,"") for c in "ABC"]+[(False,"D",9.,11.,200,"")]
    base = allocate(rows,None,18000,cost)
    queued = allocate(rows,0,18000,cost)
    assert queued == allocate(rows[::-1],0,18000,cost)
    assert queued[:2] == base[:2]
    assert max(r[4] for r in queued[2:]) == 1000
    assert sum(debit(r,DATE,cost) for r in queued) <= sum(debit(r,DATE,cost) for r in base)
    assert allocate(rows,0,50000,cost) == allocate(rows,None,50000,cost)


def test_minimum_charge_prevents_last_lot():
    row = (True,"B",9.,10.,100,"")
    need = debit(row,DATE,1)
    assert allocate([row],0,need-.01)[0][4] == 0
    assert allocate([row],0,need)[0][4] == 100


def test_opening_limit_rejection_never_funds_another_order():
    dates = pd.DatetimeIndex([DAY,pd.Timestamp("2020-02-03")])
    codes = ["600001","600002","600003"]
    panel = pd.DataFrame(dict(open=10.,close=10.,amount=1e9,factor=1.),
                         index=pd.MultiIndex.from_product([dates,codes],names=["date","code"]))
    plan = {DAY:dict.fromkeys(codes,1/3)}
    def run():
        scheduler = Scheduler(plan,0)
        _, orders = r13_offline.replay(panel,plan,scheduler,capital=30000)
        return scheduler.rows, orders.set_index("code")
    before, old = run()
    rejected = old.quantity.idxmax()
    panel.at[(dates[1],rejected),"open"] = 11.
    after, new = run()
    assert before == after and new.at[rejected,"status"] == "limit_up"
    pd.testing.assert_series_equal(old.quantity.drop(rejected),new.quantity.drop(rejected))


def test_denominator_includes_missing_orders_and_partial_is_not_a_split():
    buys = pd.DataFrame([dict(signal_date=DAY,code="A",date=DAY+pd.Timedelta(days=3),
        intent="added",session=1,notional=1000.,commission=5.,pre_status="",
        pending=300,capacity=250,rounded=200,frozen=100,quantity=100,status="partial")])
    _, stats = entries({DAY:{"A","B"}},buys,1)
    assert stats["targets"] == 2 and stats["zero"] == stats["no_order"] == 1
    assert stats["split"] == stats["completed"] == 0
    assert stats["capacity_cut"] == stats["lot_cut"] == stats["cash_cut"] == 1


def test_principal_coverage_caps_overfill_and_excludes_retained_buys():
    days = pd.to_datetime(["2020-01-31","2020-02-03","2020-02-04","2020-02-28","2020-03-02"])
    book = pd.DataFrame({"equity":1000.},index=days)
    targets = pd.DataFrame(dict(date=days[[0,0,3,3]],code=list("ABAC"),weight=.5))
    buys = pd.DataFrame(dict(date=days[[1,2,4,4]], signal_date=days[[0,0,3,3]],
                             code=list("ABAC"), side="buy", quantity=100, notional=[600.,100.,400.,250.]))
    result = coverage(targets,buys,book)
    assert result.covered1.tolist() == pytest.approx([.5,.5])
    assert result.covered2.tolist() == pytest.approx([.6,.5])
    assert result.spent2.tolist() == pytest.approx([.7,.5])
