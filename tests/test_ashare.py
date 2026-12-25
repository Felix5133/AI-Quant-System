import pandas as pd
import pytest

from scripts.ashare import BASE, rules, simulate
from scripts.ashare_size import index_panel


def panel(n=10):
    dates = pd.bdate_range("2020-01-02",periods=n)
    return pd.DataFrame(dict(open=5.,close=5.,volume=1000000.,split=1.,dividend=0.,
                              pay_date=pd.NaT,adj_close=5.), index=dates)


def test_constrained_entry_retries_until_funded():
    x = panel()
    x.iloc[1:4,2]=2000
    ledger = simulate(x,pd.Series(1,index=x.index))
    assert ledger.shares.iloc[:5].tolist()==[0,0,200,400,600]
    assert ledger.shares.iloc[-1]==19900
    assert (ledger.cash>=0).all()


def test_dividend_paid_after_sale_and_merge():
    x = panel()
    x.iloc[3,4]=.1
    x.loc[x.index[3],"pay_date"]=x.index[6]
    x.iloc[3:,:2]=4.9
    x.iloc[4,3]=.5
    x.iloc[4:,:2]=9.8
    signal=pd.Series([1,1]+[0]*8,index=x.index)
    ledger=simulate(x,signal)
    assert ledger.shares.iloc[2]==19900
    assert ledger.delta.iloc[4]==-9950
    assert ledger.receivable.iloc[5]==1990
    assert ledger.dividend_paid.iloc[6]==1990
    assert ledger.equity.iloc[-1]==pytest.approx(BASE-ledger.fee.sum()-ledger.slippage.sum())


def test_future_change_and_next_session_resale():
    x = panel(110)
    signal=pd.Series([1]+[0]*109,index=x.index)
    ledger=simulate(x,signal)
    assert ledger.delta.iloc[2]>0 and ledger.delta.iloc[3]<0
    before=rules(x)
    x.loc[x.index[70]:,"adj_close"]*=1.5
    pd.testing.assert_frame_equal(before.iloc[:70],rules(x).iloc[:70])
    assert simulate(x,signal,cost=2).equity.iloc[-1]<ledger.equity.iloc[-1]


def test_missing_session_is_not_silently_joined():
    x=panel()
    with pytest.raises(ValueError,match="calendar"):
        index_panel({"000300":x,"000905":x,"000852":x.iloc[1:]})
