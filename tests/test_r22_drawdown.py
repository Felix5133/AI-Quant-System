import pandas as pd
import pytest

from scripts.r22_drawdown import episode


def test_last_peak_first_recovery_and_truncation():
    dates = pd.bdate_range("2022-01-03",periods=6)
    nav = pd.Series([10,10,8,9,10,11],index=dates)
    row = episode(nav)
    assert row["peak"]==dates[1] and row["trough"]==dates[2]
    assert row["recovery"]==dates[4] and row["sessions_to_recover"]==2
    assert row["drawdown"]==pytest.approx(-.2)
    assert pd.isna(episode(nav.iloc[:4])["recovery"])
    with pytest.raises(ValueError):
        episode(nav.iloc[::-1])
