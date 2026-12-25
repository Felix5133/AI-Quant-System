from time import monotonic
import numpy as np
import pandas as pd
import pytest

from quant.supervisor import schedule, check_stop, transition, screen, assess, shadow
from quant.discovery import discover
from quant.holdout import _plan


def test_observed_rest_month_cannot_be_frozen():
    with pytest.raises(ValueError):
        _plan("momentum","BTCUSDT","2026-12","2025-04","0"*64,0,.1)


def test_four_jobs_are_chronological():
    months = []
    for train, valid, test in schedule():
        assert len(train)==3 and max(train)<valid<min(test)
        months.extend(test)
    assert months==list(pd.period_range("2024-05","2025-04",freq="M").astype(str))


def test_decay_never_revives_a_suspended_version():
    state = "shadow"
    bad = dict(total_return=-.01,max_drawdown=-.02)
    for expected in ("warning","reduced","suspended"):
        state = transition(state,bad,-.1)
        assert state == expected
    good = dict(total_return=.2,max_drawdown=-.01)
    assert transition(state,good,.2) == "retired"
    assert transition("retired",good,.2) == "retired"
    assert transition("shadow",dict(total_return=.1,max_drawdown=-.12),.2)=="suspended"


def test_validation_rejects_cost_fragile_strategies():
    check = dict(metrics=dict(trade_count=10,max_drawdown=-.02),ic=.1,double_cost=-.001)
    assert not screen(check)
    assert screen(dict(check,double_cost=.01))


def test_manual_and_timeout_stop(tmp_path):
    with pytest.raises(InterruptedError):
        check_stop(tmp_path,monotonic()-1)
    (tmp_path/"STOP").touch()
    with pytest.raises(InterruptedError):
        check_stop(tmp_path,monotonic()+10)


def test_prefix_returns_unchanged_by_future_bars():
    idx=pd.date_range("2024-01-01",periods=1000,freq="1h",tz="UTC")
    price=100+np.random.default_rng(17).normal(size=len(idx))
    bars=pd.DataFrame(dict(open=price,close=price,volume=100.,funding=np.nan),index=idx)
    fit, test=bars[:800],bars[800:].copy()
    spec=discover(fit,"momentum")
    before,_=assess(fit,test,spec)
    test.iloc[110:,:2]*=1.05
    after,_=assess(fit,test,spec)
    pd.testing.assert_series_equal(before[:110],after[:110])


def test_shadow_respects_monthly_stop_and_no_future_history():
    idx = pd.date_range("2024-05-28", periods=180, freq="1h", tz="UTC")
    raw = pd.DataFrame({"a":np.random.default_rng(8).normal(0,.001,len(idx))},index=idx)
    log = pd.DataFrame(dict(candidate=["a","a"], month=["2024-05","2024-06"], weight=[.125,0.]))
    ledger, weights = shadow(raw, log)
    assert (weights.iloc[:49].a==0).all()
    assert (weights.iloc[49:96].a>0).all()
    assert (weights.iloc[96:].a==0).all()
    raw.iloc[99:]=-.9
    changed, _ = shadow(raw, log)
    pd.testing.assert_series_equal(ledger.equity,changed.equity)
