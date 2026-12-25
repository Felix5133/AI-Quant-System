import numpy as np
import pandas as pd
import pytest

from scripts.r3_execution import _reserve
from scripts.r14_cash import CashSchedule, affordable, funding


DATE = 20200203
SIGNAL = pd.Timestamp("2020-01-31")


@pytest.mark.parametrize("cost",[1,2])
def test_star_minimum_applies_to_total_order_and_fee_is_not_repeated(cost):
    amount = _reserve(2000.,DATE,cost)
    assert affordable("688001",10.,0,300,amount-.01,DATE,cost) == (0,0.)
    assert affordable("688001",10.,0,300,amount,DATE,cost) == (200,amount)
    one = _reserve(2010.,DATE,cost)-amount
    assert affordable("688001",10.,200,300,one,DATE,cost) == (201,one)


@pytest.mark.parametrize("cost",[1,2])
def test_cross_minimum_commission_boundary_and_limit_to_rounded_capacity(cost):
    added = _reserve(18000.,DATE,cost)-_reserve(16000.,DATE,cost)
    assert affordable("600001",20.,800,1000,added,DATE,cost) == (900,added)
    assert affordable("600001",20.,800,900,1e6,DATE,cost) == (900,added)
    assert affordable("600001",20.,800,900,added-.01,DATE,cost) == (800,0.)
    with pytest.raises(ValueError):
        affordable("600001",20.,800,900,np.nan,DATE,cost)


def test_no_sale_credit_no_retained_topup_and_no_day_three_change():
    # A is affordable only after all baseline allocations are reserved.
    plan = {SIGNAL:{"A":.2,"B":.2}}
    orders = [(True,"A",8.,10.,100,""),(True,"B",90.,100.,100,""),
              (False,"C",10.,12.,1000,"")]
    demand = {k:(100,1e9) for k in "AB"}
    scheduler = CashSchedule(plan,True)
    for i in range(3):
        frozen = scheduler.freeze(orders,1100.,DATE+i,1,SIGNAL,demand)
        assert frozen[0][4] == 1000
        assert frozen[1][4:] == ((100,"") if i<2 else (0,"cash"))
        assert frozen[2][4] == 0
    prior = SIGNAL-pd.Timedelta(days=31)
    retained = CashSchedule({prior:{"A":.2},**plan},True)
    assert retained.freeze(orders,1100.,DATE,1,SIGNAL,demand)[1][4] == 0


def test_rejected_reserve_and_price_release_remain_separate_from_sale_cash():
    dates = pd.to_datetime(["2020-01-31","2020-02-03","2020-02-04"])
    book = pd.DataFrame(dict(equity=500.,cash=[100.,135.,135.]),index=dates)
    orders = pd.DataFrame(dict(side=["sell"],date=dates[1],notional=101.,costs=1.))
    buys = pd.DataFrame(dict(date=dates[1],reserved=[70.,20.],quantity=[100,0],
                             notional=[60.,0.],costs=[5.,0.]))
    first = funding(book,orders,buys,[dates[0]]).iloc[0]
    assert (first.free, first.rejected, first.released, first.sale_net) == (10.,20.,5.,100.)
    assert first.other == 0
