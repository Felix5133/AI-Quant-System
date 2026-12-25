import pandas as pd
import pytest

from scripts.cn_gap import repair


def test_restore_history_without_overwriting_or_using_retirement_as_signal(monkeypatch):
    monkeypatch.setattr("scripts.cn_gap_hf.st_flags", lambda x: x.is_st)
    dates = pd.date_range("2021-05-17", periods=3)
    tencent = pd.DataFrame(dict(code="000005", date=dates, open=2.,close=2.,high=2.,low=2.,lots=400))
    bs = tencent[["date","code","open","close"]].assign(suspended=[False,True,False],
        amount=80001.,is_st=False, pre_close=2.)
    primary = bs.iloc[:1].rename(columns={"is_st":"st"}).assign(date=pd.Timestamp("2021-05-14"),
        tradable=True,factor=1.).drop(columns="suspended").set_index(["date","code"])
    stocks = pd.DataFrame(dict(stock_code=["000005"],ipo_date=["1999-05-01"],out_date=["2021-05-19"]))
    actions = pd.DataFrame(dict(stock_code=["000005","000005"],
        ex_date=pd.to_datetime(["2010-05-01","2021-05-18"]).astype("datetime64[us]"), back_factor=[2.,3.]))
    rows, checks = repair(primary, tencent, actions, stocks, bs)
    assert rows.index.tolist()==[(dates[0],"000005")]
    assert rows.factor.iloc[0]==2 and rows.amount.iloc[0]==80001.
    assert not checks.price_diff.any()
    overlap, _ = repair(pd.concat([primary,rows]), tencent, actions, stocks, bs)
    assert overlap.empty
    with pytest.raises(ValueError, match="invalid supplementary"):
        repair(primary, tencent.assign(high=1.), actions, stocks, bs)
