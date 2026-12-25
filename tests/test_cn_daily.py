"""Synthetic checks only. No performance evidence."""
from hashlib import sha256

import pandas as pd
import pytest

from scripts.cn_daily import clean, verify


def sample():
    prices = pd.DataFrame(dict(
        code=["000001"] * 4 + ["000002"] * 2,
        date=pd.to_datetime(["2021-01-04","2021-01-05","2021-01-06","2021-01-07",
                             "2021-01-04","2021-01-05"]),
        open=[10,5,5,9,3,4], close=[10,5,5,9,3,4],
        amount=[100,80,0,100,30,40], volume=[10,16,0,11,10,10],
        is_st=[False,None,False,False,False,True]))
    factors = pd.DataFrame(dict(code=["000001","000001","000002"],
        date=pd.to_datetime(["2021-01-04","2021-01-05","2021-01-05"]),
        factor=[1.,2.,4.]))
    listing = pd.DataFrame(dict(ipo_date=pd.to_datetime(["2018-05-02","2019-01-02"]),
        out_date=pd.to_datetime(["2021-01-07",None])), index=["000001","000002"])
    return prices, factors, listing


def test_split_reference_and_no_future_adjustments():
    prices, factors, listing = sample()
    result = clean(prices, factors, listing)
    assert result.code.tolist() == ["000001", "000001", "000002", "000001"]
    assert result.factor.tolist() == [1.,2.,4.,2.]
    assert result.pre_close.iloc[1] == 5
    assert pd.isna(result.pre_close.iloc[2])
    assert result.is_st.tolist() == [False,True,True,False]
    assert result.suspended.tolist() == [False,False,False,True]
    factors.loc[1,"factor"] = 5.
    assert clean(prices, factors, listing).factor.iloc[0] == 1.


def test_invalid_keys_or_prices_rejected():
    prices, factors, listing = sample()
    with pytest.raises(ValueError, match="duplicate"):
        clean(pd.concat([prices,prices]), factors, listing)
    prices.loc[0, "close"] = 0
    with pytest.raises(ValueError, match="invalid quotes"):
        clean(prices, factors, listing)


def test_archive_damage(tmp_path):
    path = tmp_path / "test"
    path.write_bytes(b"source")
    expected = sha256(b"source").hexdigest()
    verify(path, expected)
    path.write_bytes(b"source!")
    with pytest.raises(ValueError, match="fingerprint"):
        verify(path, expected)
