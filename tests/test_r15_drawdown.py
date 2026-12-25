import numpy as np
import pandas as pd
import pytest

from scripts.r15_drawdown import beta, episode, holdings_pnl, regime, shadow


def test_last_peak_first_bottom_and_unrecovered():
    equity = pd.Series([10.,9.,10.,8.,8.,9.,10.])
    assert episode(equity) == (2,3,6)
    assert episode(equity.iloc[:-1]) == (2,3,None)
    with pytest.raises(ValueError):
        episode(pd.Series([1.,np.nan]))


def test_today_and_future_have_no_effect_on_prior_state_or_beta():
    rng = np.random.default_rng(15)
    m = pd.Series(rng.normal(0,.01,500))
    net = .6*m+.0001
    close = (1+m).cumprod()
    shifted = close.copy()
    shifted.iloc[400:] *= .1
    pd.testing.assert_series_equal(regime(close).iloc[:401],regime(shifted).iloc[:401])
    assert regime(close).iloc[401].startswith("above")
    assert regime(shifted).iloc[401].startswith("below")
    b = beta(net,m)
    assert b.iloc[:120].isna().all()
    np.testing.assert_allclose(b.iloc[120:],.6)
    net.iloc[400:] = -1.
    assert beta(net,m).iloc[400] == pytest.approx(.6)


def test_partial_month_keeps_drifted_weights():
    days = pd.to_datetime(["2023-07-31","2023-08-01","2023-08-02"])
    marks = pd.DataFrame(dict(A=[1,2,3],B=[1,1,1]),index=days)
    stocks = pd.DataFrame(dict(month=days[-1],date=days[0],code=["A","B"],
                               pool_weight=.5,weight=[1.,0.]))
    path = shadow(stocks,marks)
    assert path.pool.iloc[-1] == pytest.approx(1/3)
    assert path.target.iloc[-1] == pytest.approx(.5)


def test_fractional_cash_reconciles_to_ledger_and_peak_not_counted():
    days = pd.to_datetime(["2023-07-31","2023-08-01","2023-08-02"])
    panel = pd.DataFrame(dict(tradable=True,delisted=False,close=[10.,10.,6.],
                              factor=[1.,1.,1.5]),
                         index=pd.MultiIndex.from_product([days,["A"]],names=["date","code"]))
    fraction = 5./1.5
    book = pd.DataFrame(dict(equity=[10.,10.,6.+fraction],cash=[10.,0.,fraction],
                             positions=[0,1,1]),index=days)
    orders = pd.DataFrame([dict(date=days[1],signal_date=days[0],code="A",side="buy",
                                quantity=1,notional=10.,costs=0.)])
    part = holdings_pnl(book,orders,panel,{days[0]:({"A":"X"}, {})},days[1],days[2])
    assert part.date.tolist() == [days[2]]
    assert part.fraction_cash.item() == pytest.approx(fraction)
    assert part.pnl.item() == pytest.approx(6.+fraction-10.)
