"""Only synthetic inputs. No exchange credentials or live connectivity."""
import numpy as np
import pandas as pd
import pytest

from scripts.r3_execution import _allocate, replay


A, B = "000001","600000"


def panel(n=6):
    days = pd.bdate_range("2024-04-01",periods=n)
    idx = pd.MultiIndex.from_product([days,[A,B]],names=["date","code"])
    data = pd.DataFrame(dict(open=10.,close=10.,factor=1.,amount=1e8,st=False,
                             tradable=True,delisted=False),index=idx)
    return days,data


@pytest.mark.parametrize("price", [9.01,9.5,10.,10.85,10.99])
def test_cash_and_volume_sizing_frozen_before_any_open(price):
    days,x = panel()
    x.loc[(days[1],A),"open"] = price
    x.loc[(days[1],B),"open"] = 20.-price
    ledger,orders = replay(x,{days[0]:{A:.5,B:.5}},20_000)
    opening = orders[orders.date.eq(days[1])]
    assert opening.quantity.tolist()==[900,900]
    assert ledger.cash.min()>=0
    assert (orders.date>orders.signal_date).all()
    assert not orders.duplicated(["date","code"]).any()


@pytest.mark.parametrize("event",["limit","halt","missing","tick"])
def test_no_auction_reallocation_after_rejection(event):
    days,x = panel()
    if event=="limit":
        x.loc[(days[1],A),"open"] = 11.
    elif event=="halt":
        x.loc[(days[1],A),"tradable"] = False
    elif event=="missing":
        x = x.drop((days[1],A))
    else:
        x.loc[(days[1],A),"open"] = 10.005
    _,orders = replay(x,{days[0]:{A:.5,B:.5}},20_000)
    opening = orders[orders.date.eq(days[1])]
    assert opening.quantity.tolist()==[0,900]


def test_sale_proceeds_unavailable_until_next_session():
    days,x = panel()
    l,o = replay(x,{days[0]:{A:1.},days[1]:{B:1.}},10_000)
    assert o[o.date.eq(days[2])].quantity.tolist()==[900,0]
    assert o[o.date.eq(days[2])].status.tolist()==["filled","cash"]
    assert o[o.date.eq(days[3])].quantity.tolist()==[900]
    assert l.positions.tolist()[:4]==[0,1,0,1]


def test_explicit_ceiling_and_previous_volume_only():
    d,x = panel()
    x["limit_up"] = 12.
    x.loc[(d[0],A),"amount"] = 2_300_000.
    plan = {d[0]:{A:.6}}
    _,o = replay(x,plan,10_000)
    assert o.quantity.tolist()==[100,500]
    x.loc[(d[1],A),["amount","close"]] = [0.,8.]
    _,t = replay(x,plan,10_000)
    pd.testing.assert_frame_equal(o.iloc[:1],t.iloc[:1])
    assert t.status.iloc[1]=="capacity"
    _,stress = replay(x,plan,10_000,participation=.0005)
    assert stress.status.iloc[0]=="capacity"


def test_st_cancels_unfilled_increases_but_allows_exit():
    d,x = panel()
    x.loc[(d[0],A),"amount"] = 1_100_000
    x.loc[(slice(d[2],d[3]),A),"st"] = True
    plan = {d[0]:{A:.5},d[2]:{}}
    _,o = replay(x,plan,10_000)
    assert o.quantity.tolist()==[100,0,100]
    assert o.status.tolist()==["partial","st","filled"]
    _,t = replay(x,{d[0]:{A:.5}},10_000)
    assert t.quantity.tolist()==[100,0]


def test_split_ledger_and_historical_fees():
    d,x = panel()
    x.loc[(slice(d[2],None),A),["close","open","factor"]] = [5.,5.,2.]
    plan = {d[0]:{A:.5},d[2]:{}}
    l,o = replay(x,plan,10_000)
    assert o.quantity.tolist()==[500,1000]
    assert l.returns.iloc[2]==pytest.approx(0.)
    assert o.commission.tolist()==[5.,5.]
    assert o.stamp.tolist()==[0.,2.5]
    assert o.transfer.tolist()==[.05,.05]
    assert l.equity.iloc[-1]==pytest.approx(10_000-o.costs.sum())
    _,stress = replay(x,plan,10_000,cost=2)
    assert stress.impact.equals(o.impact*2)
    assert stress.transfer.equals(o.transfer)
    assert stress.stamp.equals(o.stamp)


def test_sparse_delisting_and_delayed_observations_preserve_prefix():
    d,x = panel()
    x.loc[(d[2],A),"tradable"] = False
    x.loc[(d[3],A),"delisted"] = True
    x.loc[(d[3],A),["open","close","factor","amount"]] = np.nan
    target = {d[0]:{A:.5},d[1]:{}}
    ledger,orders = replay(x,target,10_000)
    prior,_ = replay(x.loc[:d[2]],target,10_000)
    pd.testing.assert_frame_equal(ledger.iloc[:3],prior)
    assert ledger.writeoff.iloc[3]==5000
    assert ledger.stale.sum()==1
    assert orders.quantity.tolist()==[500,0,0]


def test_star_minimum_and_limit_up():
    d,x = panel()
    code = "688001"
    x = x.rename(index={A:code},level="code")
    x.loc[(d[1],code),"open"] = 12.
    _,o = replay(x,{d[0]:{code:.25}},10_000)
    assert o.status.tolist()==["limit_up","filled"]
    assert o.quantity.tolist()==[0,250]
    _,t = replay(x,{d[0]:{code:.199}},10_000)
    assert t.empty


@pytest.mark.parametrize("budget,cost,expected", [
    (1309.6901413257383,2,248),  # 2023-03-01 remaining allowance, 100–200 double
    (1309.6901413257383,3,247),
    (1055.,3,0),  # commission leaves less than the 200-share minimum
])
def test_star_reserve_covers_minimum_commission(budget,cost,expected):
    request = (True,"688055",3.48,5.22,1851,"")
    [order] = _allocate([request],budget,20230301,cost)
    assert order[4:] == (expected,"" if expected else "cash")
    unit = 5.22 * (1 + .00001 + .0005 * cost)
    assert (expected * unit + 5 * cost if expected else 0) <= budget
    assert max(200,expected + 1) * unit + 5 * cost > budget


@pytest.mark.parametrize("rate",[0,-1,np.inf,np.nan,1.01])
def test_invalid_participation(rate):
    d,x = panel()
    with pytest.raises(ValueError):
        replay(x,{d[0]:{A:.5}},participation=rate)
