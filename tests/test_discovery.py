import json

import numpy as np
import pandas as pd
import pytest

from quant.discovery import FAMILIES, discover, factor, generate


@pytest.fixture
def bars():
    idx = pd.date_range("2024-01-01", periods=24*120, tz="UTC", freq="1h")
    rng = np.random.default_rng(376)
    price = 100*np.exp(rng.normal(0, .001, len(idx)).cumsum())
    return pd.DataFrame(dict(open=price, close=price, volume=rng.random(len(idx)),
                             funding=np.where(idx.hour%8 == 0, rng.normal(size=len(idx)), np.nan)),
                        index=idx)


@pytest.mark.parametrize("name", FAMILIES)
def test_frozen_signal_and_causality(name, bars):
    train = bars.iloc[:24*91].copy()
    spec = json.loads(json.dumps(discover(train, name), allow_nan=False))
    assert pd.Timestamp(spec["last_label"]) < train.index[-24]
    train.iloc[-24:] *= 3
    assert discover(train, name) == spec
    before = factor(bars, spec)
    signal = generate(bars, spec)
    assert signal.isin([-1, 0, 1]).all()
    assert (signal.diff().loc[signal.index.hour%6 != 0] == 0).all()
    bars.iloc[-100:] *= 10
    pd.testing.assert_series_equal(before.iloc[:-100], factor(bars, spec).iloc[:-100])
    pd.testing.assert_series_equal(signal.iloc[:-100], generate(bars, spec).iloc[:-100])


def test_ic_and_calibration_use_exact_trade_times(bars):
    train = bars.iloc[:24*91]
    spec = discover(train, "momentum")
    fit = train.iloc[:-24]
    x = factor(fit, spec).iloc[48:-8:6]
    y = fit.open.iloc[56::6].to_numpy()/fit.open.iloc[50:-6:6].to_numpy()-1
    assert spec["observations"] == len(y)
    assert spec["ic"] == pytest.approx(np.corrcoef(x,y)[0,1])
    assert spec["lower"] == pytest.approx(x.quantile(.25))
    assert spec["upper"] == pytest.approx(x.quantile(.75))


def test_reject_corrupt_or_degenerate_training(bars):
    with pytest.raises(ValueError):
        discover(bars.drop(bars.index[1500]), "breakout")
    with pytest.raises(ValueError):
        discover(bars.assign(close=100.), "momentum")
    with pytest.raises(ValueError):
        discover(bars.assign(funding=.01), "funding")
