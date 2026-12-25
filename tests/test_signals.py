import numpy as np
import pandas as pd
import pytest

from quant.signals import features, signals


def make_bars(freq="1h"):
    index = pd.date_range("2025-01-01", periods=400, freq=freq, tz="UTC")
    return pd.DataFrame({"close": np.arange(100., 500.), "funding": np.nan}, index=index)


@pytest.mark.parametrize("freq,day", [("15min", 96), ("1h", 24), ("4h", 6)])
def test_elapsed_windows_and_settlement(freq, day):
    bars = make_bars(freq)
    bars.iloc[1, 1] = 0.0001
    f = features(bars)
    s = signals(bars)
    assert f.momentum_24h.iloc[day] == pytest.approx(day / 100)
    assert s["momentum"].iloc[day-1:day+1].tolist() == [0, 1]
    assert s["trend_following"].iloc[2*day-2:2*day].tolist() == [0, 1]
    assert s["mean_reversion"].iloc[day-2:day].tolist() == [0, -1]
    assert s["funding_rate"].iloc[:day//3+2].tolist() == [0] + [-1]*(day//3) + [0]
    assert s["buy_hold"].eq(1).all()


def test_future_changes_and_truncation_do_not_change_past():
    bars = make_bars()
    bars.iloc[::8, 1] = 0.0001
    changed = bars.copy()
    changed.iloc[200:, 0] *= 0.1
    changed.iloc[200:, 1] = -0.001
    for other in (changed, bars.iloc[:200]):
        pd.testing.assert_frame_equal(features(bars).iloc[:200], features(other).iloc[:200])
        actual = signals(other)
        for name, expected in signals(bars).items():
            pd.testing.assert_series_equal(expected.iloc[:200], actual[name].iloc[:200])


def test_flat_market_and_missing_bar():
    bars = make_bars()
    bars["close"] = 10.
    for name, target in signals(bars).items():
        if name != "buy_hold":
            assert target.eq(0).all()
    with pytest.raises(ValueError, match="regular"):
        signals(bars.drop(bars.index[10]))
