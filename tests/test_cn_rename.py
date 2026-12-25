"""Synthetic fixtures, no network or local market archive required."""
import pandas as pd
import pytest

from scripts import cn_gap_hf
from scripts.cn_rename import linked_actions, NEW, OLD


def test_carry_old_ticker_factor_even_if_future_is_missing():
    frame = pd.DataFrame({
        "date":pd.to_datetime(["2020-01-02", "2025-02-17", "2025-02-18", "2025-06-01"]),
        "code":[OLD, NEW, NEW, NEW], "factor":[5.98, 1., 5.98, 6.]})
    def as_of_change(history):
        merged = linked_actions(history)
        assert merged.code.eq(NEW).all()
        return merged.loc[merged.date <= "2025-02-17", "factor"].tolist()
    assert as_of_change(frame.iloc[:2]) == as_of_change(frame) == [5.98]
    assert linked_actions(frame).factor.tolist() == [5.98,5.98,6.]
    frame.loc[1, "factor"] = 8.
    with pytest.raises(ValueError, match="review changed"):
        linked_actions(frame)


def test_st_intervals_are_inclusive_and_index_aligned(monkeypatch):
    periods = pd.DataFrame({"code":[OLD, OLD],
        "start":pd.to_datetime(["2021-01-04","2021-02-01"]),
        "end":pd.to_datetime(["2021-01-06","2021-02-08"])})
    monkeypatch.setattr(cn_gap_hf, "load_st", lambda: periods)
    data = pd.DataFrame({"code":[OLD, OLD, OLD, NEW, OLD, OLD],
        "date":pd.to_datetime(["2021-01-06","2021-01-07","2021-01-04","2021-01-05",
                               "2021-02-03","2020-12-31"])}, index=[10,0,2,2,6,1])
    result = cn_gap_hf.st_flags(data)
    assert result.index.equals(data.index)
    assert result.tolist() == [True,False,True,False,True,False]
    data.loc[10,"date"] = pd.Timestamp("2030-01-02")
    with pytest.raises(ValueError, match="outside ST coverage"):
        cn_gap_hf.st_flags(data)
