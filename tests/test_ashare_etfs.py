"""Synthetic corporate actions and snapshot integrity."""
import pandas as pd
import pytest

from scripts import ashare_etfs as etfs


def test_cash_entitlement_does_not_move_previous_quotes():
    dates = pd.date_range("2022-01-03",periods=3)
    prices = pd.DataFrame(dict(open=[10.,9.,9.5],close=[10.,9.,9.9]),index=dates)
    result = etfs._adjust(prices, [(dates[1],1.,dates[2])], None)
    assert result.adj_close.to_list() == pytest.approx([10.,10.,11.])
    assert result.dividend.to_list() == [0.,1.,0.]
    assert result.pay_date.iloc[1] == dates[2]
    assert result.close.equals(prices.close)


def test_split_at_next_tradable_open_only():
    idx = pd.to_datetime(["2022-09-01","2022-09-05"])
    prices = pd.DataFrame(dict(open=[1.,2.],close=[1.,2.]),index=idx)
    result = etfs._adjust(prices, [], ("2022-09-05",.5))
    assert result.adj_open.to_list() == [1.,1.]
    assert result.split.to_list() == [1.,.5]
    with pytest.raises(ValueError):
        etfs._adjust(prices, [], ("2022-09-02",.5))


def test_damaged_archives_rejected_before_decoding(tmp_path, monkeypatch):
    monkeypatch.setattr(etfs,"ROOT",tmp_path)
    p=tmp_path/"510500-2016-11-04-2018-12-31-raw.json"
    p.write_bytes(b"broken")
    p.with_suffix(".meta").write_text("{}")
    with pytest.raises(ValueError,match="changed ETF archive"):
        etfs._archive(("510500","",etfs.PERIODS[0]))
