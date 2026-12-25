import numpy as np
import pandas as pd
import pytest

from quant.allocation import replay_weights


def test_no_future_in_risk_or_drift():
    idx = pd.date_range("2025-03-01", periods=800, freq="1h", tz="UTC")
    x = pd.DataFrame(np.random.default_rng(99).normal(0,.001,(800,6)),index=idx)
    w = pd.Series(1/6, index=x.columns)
    ledger, weights = replay_weights(x,w,744)
    assert ledger.iloc[0].allocation_cost == pytest.approx(weights.iloc[0].sum()*.0001)
    assert ledger.equity.iloc[-1] == pytest.approx((1+ledger.net).prod())
    assert ledger.turnover.iloc[-1] > .5
    x.iloc[755] = -.3
    shock, changed = replay_weights(x,w,744)
    pd.testing.assert_frame_equal(ledger.iloc[:11],shock.iloc[:11])
    pd.testing.assert_frame_equal(weights.iloc[:12],changed.iloc[:12])
    assert (changed.iloc[12:] == 0).all().all()
    assert "drawdown" in shock.reasons.iloc[12]
