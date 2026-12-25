from types import SimpleNamespace
import pandas as pd
import pytest
from scripts.r5_pending import remaining
from scripts.r5_study import fill, freeze, study


def test_split_and_opening_fill_reduce_the_pending_quantity():
    assert remaining("600001",100000,.1,10,2000,1.5,100)==1100
    with pytest.raises(ValueError,match="share count"):
        remaining("600001",100000,.1,10,2001,1.,100)


def test_no_order_larger_than_budget_or_lot():
    data = pd.DataFrame(dict(code=["600001"],date=pd.Timestamp("2026-01-05"),
                             pre_close=10.,capacity=10000.,remainder=500))
    assert freeze(data,{"600001":80000},.01,1,1100)[0][4]==0
    assert freeze(data,{"600001":20000},.01,1,9000)[0][4]==200


@pytest.mark.parametrize("high,amount,reason",[(11.,200000,"limit"),(10.2,220000,"invalid_vwap")])
def test_reject_invalid_prices_even_in_high_scenario(high,amount,reason):
    bar=SimpleNamespace(high=high,low=9.9,volume=20000,amount=amount)
    assert fill((True,"600001",9.,11.,300,""),bar,.01,1,True,20260105)[3]==reason


def test_execution_volume_affects_fill_but_never_submission():
    day=pd.Timestamp("2026-01-05")
    data=pd.DataFrame(dict(strategy="s",date=day,code=["600001"],pre_close=10.,
                           capacity=10000.,budget=9000.,equity=1e6,close=11.,remainder=500))
    bars=pd.DataFrame(dict(code="600001",date=day,low=9.,high=10.5,amount=500000.,
        volume=50000.,time=[day+pd.Timedelta(minutes=m) for m in (575,585)]))
    def base():
        return study(data,bars)[0].query("case=='base'").iloc[0]
    a=base()
    bars.loc[1,["amount","volume"]]=[150000.,15000.]
    b=base()
    assert a.submitted==b.submitted==500
    assert a.quantity==500 and b.quantity==100
    assert b.pnl==pytest.approx(100-5-.5-.01)
    assert b.bar_end-b.decision==pd.Timedelta(minutes=10)
