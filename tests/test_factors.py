import numpy as np
import pandas as pd
import pytest

from quant.factors import analyze, forward, groups


def test_label_starts_at_execution():
    b = pd.DataFrame({"open": [1, 2, 10, 15, 20]})
    assert forward(b, 2).iloc[0] == 1
    assert forward(b, 2).iloc[1:].isna().all()
    with pytest.raises(ValueError):
        forward(b, 0)


def test_groups_use_strictly_earlier_history():
    x = pd.Series([1., 2., 3., 4., 0., 99.])
    assert groups(x, 3).iloc[3:5].tolist() == [1, -1]
    pd.testing.assert_series_equal(groups(x, 3)[:5], groups(x[:5], 3))
    assert groups(x, 3)[:3].isna().all()


def test_no_upsampling_or_spurious_correlation():
    index = pd.date_range("2025-01-01", periods=180, freq="4h", tz="UTC")
    bars = pd.DataFrame(dict(open=10., close=10., funding=np.nan), index=index)
    result = analyze(bars)
    assert set(result.hours) == {4, 24, 72, 168}
    assert result[["ic", "rank_ic"]].isna().all().all()
