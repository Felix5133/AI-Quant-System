"""Synthetic return identities, not alpha evidence."""
import json

import numpy as np
import pandas as pd
import pytest

from quant.portfolio import METHODS, allocate, attribution, regimes


@pytest.fixture
def panel():
    return pd.DataFrame(np.random.default_rng(42).normal(0, .01, (200, 6)),
                        columns=list("abcdef"))


@pytest.mark.parametrize("method", METHODS)
def test_no_leverage_or_dead_sleeves(panel, method):
    panel["flat"] = 0.
    panel["copy"] = panel.a
    w = allocate(panel, method)
    assert w.index.equals(panel.columns)
    assert w["flat"] == 0 and w.between(0, .35).all()
    assert w.sum() <= 1+1e-10
    if method != "kelly":
        assert w.sum() == pytest.approx(1.)
    if method == "min_variance":
        assert (panel @ w).var() <= panel.drop(columns="flat").mean(axis=1).var()


def test_restricted_universe_and_lossy_kelly(panel):
    assert allocate(panel[["a","b"]], "equal").sum() == pytest.approx(.7)
    assert allocate(-panel.abs(), "kelly").sum() < 1e-7
    assert allocate(panel*0, "risk_parity").sum() == 0
    with pytest.raises(ValueError):
        allocate(panel.iloc[::-1], "equal")
    with pytest.raises(ValueError):
        allocate(panel.assign(a=np.nan), "hrp")


def test_euler_budget_independent_assets():
    x = pd.DataFrame(np.tile([[1,2],[-1,2],[1,-2],[-1,-2]],(10,1))*.01)
    target = pd.Series([.8,.2])
    w = allocate(x, "risk_parity", cap=1, budgets=target)
    rc = w*(x.cov() @ w)
    np.testing.assert_allclose(rc/rc.sum(), target, atol=1e-5)
    assert allocate(x, "risk_parity", cap=1)[0] == pytest.approx(2/3)
    with pytest.raises(ValueError):
        allocate(x, "risk_parity", budgets=-target)


def test_regime_at_open_is_invariant_to_current_bar():
    idx = pd.date_range("2025-01-01", periods=200, freq="1h", tz="UTC")
    bars = pd.DataFrame(dict(close=np.arange(200)+10., volume=50.), index=idx)
    state = regimes(bars)
    bars.iloc[140,1] = .01
    changed = regimes(bars)
    pd.testing.assert_series_equal(state[:141], changed[:141])
    assert changed.iloc[141] == "low_liquidity" and state.iloc[141] == "bull"


def test_recover_exposure(panel):
    y = .001 + 2*panel.a - .5*panel.b
    result = attribution(y, panel)
    json.dumps(result, allow_nan=False)
    assert result["alpha_per_bar"] == pytest.approx(.001)
    assert result["betas"]["b"] == pytest.approx(-.5)
    assert result["r_squared"] == pytest.approx(1)
    with pytest.raises(ValueError):
        attribution(y, panel.assign(other=panel.b))
    with pytest.raises(ValueError):
        attribution(y[::-1], panel)
