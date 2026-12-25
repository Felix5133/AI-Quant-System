"""Synthetic execution scenarios. No strategy inference."""

import numpy as np
import pandas as pd
import pytest

from quant.engine import run
from quant.events import replay


@pytest.fixture
def market():
    idx = pd.date_range("2025-01-01", periods=6, freq="1h", tz="UTC")
    bars = pd.DataFrame(dict(open=[100, 100, 100, 110, 120, 105],
                             close=[100, 100, 101, 112, 111, 100],
                             funding=[np.nan, np.nan, .1, .01, .01, .01],
                             volume=[10, 5, 0, 10, 5, 100]), index=idx)
    return bars, pd.Series([1, 1, -1, -1, 0, 0], index=idx)


def test_reversal_and_settlement(market):
    expected, _ = run(*market)
    actual, orders = replay(*market)
    pd.testing.assert_frame_equal(actual, expected)
    assert orders.filled_qty.tolist() == [1, -2, 1]
    assert orders.fill_price.tolist() == [100, 120, 100]
    assert orders.kind.tolist() == ["target", "target", "terminal"]
    assert orders.iloc[-1].fill_time == market[0].index[-1] + pd.Timedelta(hours=1)


def test_delayed_arrival(market):
    ledger, orders = replay(*market, delay_bars=3)
    assert ledger.position.tolist() == [0, 0, 0, 1, 1, -1]
    event = orders.iloc[0]
    assert event.signal_time == market[0].index[1]
    assert event.signal_time < event.submit_time < event.arrival_time < event.fill_time
    assert event.fill_time == market[0].index[3]


def test_partial_cancel_and_zero_capacity(market):
    ledger, orders = replay(*market, participation=.1)
    assert ledger.position.tolist() == [0, 0, .5, .5, -.5, -1]
    assert orders.status.tolist() == ["PARTIALLY_FILLED", "REJECTED",
                                      "PARTIALLY_FILLED", "FILLED", "FILLED"]
    assert pd.isna(orders.loc[1, "fill_time"])
    assert ledger.transaction_costs.iloc[3] == 0
    assert ledger.funding_cost.iloc[3] == pytest.approx(.55)
    assert ledger.transaction_costs.sum() == pytest.approx((50+120+52.5+100)*.00075)


def test_reject_small_and_no_order(market):
    ledger, orders = replay(*market, min_notional=121)
    assert orders.reason.tolist() == ["MIN_NOTIONAL"] * 4
    assert (ledger.equity == 100).all()
    assert replay(market[0], market[1]*0)[1].empty


def test_only_past_volume_controls_fill(market):
    bars, signal = market
    base, _ = replay(bars, signal, participation=.1)
    bars.loc[bars.index[2]:, "volume"] = 999
    stress, _ = replay(bars, signal, participation=.1)
    pd.testing.assert_frame_equal(base.iloc[:3], stress.iloc[:3])


@pytest.mark.parametrize("options", [{"delay_bars": 1}, {"delay_bars": 2.5},
                                     {"participation": np.nan}, {"participation": 2},
                                     {"slippage_bps": -1}, {"min_notional": np.inf}])
def test_invalid_assumptions(market, options):
    with pytest.raises(ValueError):
        replay(*market, **options)
