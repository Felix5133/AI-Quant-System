"""Synthetic raw quote tests. No market-data connection required."""
import json

import pandas as pd
import pytest

from scripts import cn_st


def quotes():
    return pd.DataFrame([
        ["2021-04-01", "sz.000005", 10, 10, 1e7, 0, 1, 10],
        ["2021-04-02", "sz.000005", 10, 10, None, 1, 0, 10],
        ["2021-04-06", "sz.000005", 9.5, 9.5, 2e7, 1, 1, 10],
    ], columns=cn_st.FIELDS.split(","))


def test_halt_does_not_erase_risk_history():
    frame = quotes()
    frame.loc[1, ["open", "close", "preclose"]] = None
    data = cn_st.normalize(frame, "sz.000005")
    assert data.code.eq("000005").all()
    assert data.is_st.tolist() == [False, True, True]
    assert data.suspended.tolist() == [False, True, False]
    assert data.amount.tolist() == [1e7, 0, 2e7]
    assert pd.isna(data.open.iloc[1])
    assert data.pre_close.iloc[-1] == 10


@pytest.mark.parametrize("column,value", [("open", 0), ("amount", None),
    ("preclose", float("inf")), ("code", "sh.600519"), ("isST", None),
    ("tradestatus", 3), ("date", "2021-04-02")])
def test_unverified_inputs_stop_replay(column, value):
    data = quotes()
    data[column] = data[column].astype(object)
    data.loc[0, column] = value
    with pytest.raises(ValueError):
        cn_st.normalize(data, "sz.000005")


def test_offline_manifest_cannot_be_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(cn_st, "ROOT", tmp_path)
    monkeypatch.setattr(cn_st, "roster", lambda: {"000005":"sz.000005"})
    path = tmp_path / "000005.csv"
    quotes().to_csv(path, index=False)
    cn_st.load_st(seal=True)
    first = json.loads((tmp_path / "manifest.json").read_bytes())
    data = quotes()
    data.loc[0, "isST"] = 1
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="changed"):
        cn_st.load_st(seal=True)
    assert json.loads((tmp_path / "manifest.json").read_bytes()) == first
