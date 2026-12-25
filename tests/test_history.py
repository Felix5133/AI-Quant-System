"""Synthetic UTC calendar checks. Archive corruption tests live in test_data."""
import pandas as pd
import pytest

from quant import history


def test_hourly_research_boundary_and_leap_day(monkeypatch):
    seen = []

    def monthly(symbol, interval, month, fetch):
        assert (symbol, interval, fetch) == ("BTCUSDT", "1h", False)
        assert "2024-01" <= month <= "2025-04"
        seen.append(month)
        start = pd.Timestamp(month + "-01", tz="UTC")
        index = pd.date_range(start, start + pd.offsets.MonthBegin(), freq="1h", inclusive="left")
        return pd.DataFrame({"close": 10.}, index=index)

    monkeypatch.setattr(history, "load", monthly)
    bars = history.history("BTCUSDT")
    assert len(set(seen)) == len(seen) == 16
    assert len(bars.loc["2024-02-29"]) == 24
    assert len(bars) == 11664
    assert bars.index[-1] == pd.Timestamp("2025-04-30 23:00", tz="UTC")


def test_bad_window_cannot_be_silently_shortened(monkeypatch):
    monkeypatch.setattr(history, "MONTHS", ("2024-01",))
    monkeypatch.setattr(history, "load", lambda *args, **kwargs: pd.DataFrame())
    with pytest.raises(ValueError, match="Incomplete"):
        history.history("ETHUSDT")
