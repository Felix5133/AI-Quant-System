import pandas as pd
import numpy as np
import pytest
from scripts.cn_selection import attach, bucket, choose, score, features


def test_bands_are_half_open_cny():
    actual = bucket(pd.Series([19,20,49,50,100,200,499,500])*1e8)
    assert actual.isna().tolist() == [True,False,False,False,False,False,False,True]
    assert list(actual.dropna()) == ["20-50","20-50","50-100","100-200","200-500","200-500"]


def test_day_of_publication_and_late_restatement():
    dates = pd.date_range("2023-05-01", periods=4)
    left = pd.DataFrame(dict(date=dates, code="000001"))
    events = pd.DataFrame(dict(code="000001", available_date=dates[:3],
        report_date=pd.to_datetime(["2020-12-31","2021-12-31","2019-12-31"]), profit=[1,2,9]))
    a = attach(left, events, "report_date", ["profit"])
    assert np.isnan(a.profit[0])
    assert list(a.profit[1:]) == [1,2,2]
    with pytest.raises(ValueError):
        attach(left, pd.concat([events,events]), "report_date", ["profit"])


def test_rolling_factors_future_invariant_and_no_suspension_fill():
    idx = pd.bdate_range("2020-01-01", periods=90, name="date")
    p = pd.DataFrame({"a":np.arange(90)+1., "b":1.}, index=idx)
    p.columns.name = "code"
    p.iloc[50:62,1] = np.nan
    dates = idx[[65,75]]
    old = features(p, p*1000, dates)
    p.iloc[76:] *= 10
    pd.testing.assert_frame_equal(old, features(p, p*1000, dates))
    assert np.isnan(old.loc[(dates[0],"b"),"vol"])
    assert old.loc[(dates[0],"a"),"vol"] > 0


def test_dated_shares_st_financial_and_ranks():
    codes = ["000001","000002","000003","000004"]
    day = pd.Timestamp("2021-06-30")
    m = pd.DataFrame(dict(date=day, code=codes, st=[False,False,True,False],
        tradable=True, close=20., adv=2e7, impact=1., vol=[.2,.1,.4,.6]))
    s = pd.DataFrame(dict(code=codes, end_date=day-pd.Timedelta(days=10),
        available_date=day-pd.Timedelta(days=1), shares=2e8))
    f = pd.DataFrame(dict(code=codes, report_date=pd.Timestamp("2019-12-31"),
        available_date=[day-pd.Timedelta(days=1)]*3+[day], roe=[1,10,5,4],
        ocfps=[1,2,3,4], eps=1, bps=5, profit=[-1,3,4,10]))
    s = pd.concat([s, s.iloc[:1].assign(available_date=day, shares=5e9)])
    frame, pool = score(m,f,s)
    assert list(pool.code)==codes[:2]
    assert frame.band.eq("20-50").all()
    assert pool.equal.iloc[1]>pool.equal.iloc[0]
    assert pool.value.tolist() == [.5,1.]


def test_buffer_uses_previous_targets_never_reenters_ineligible_stocks():
    d = pd.date_range("2020-01-01", periods=3)
    a = pd.DataFrame(dict(code=[f"{i:06}" for i in range(70)], equal=np.arange(70, dtype=float), date=d[0]))
    b = a.iloc[:-1].assign(date=d[1])
    b.loc[60,"equal"] = 10.5
    b.loc[66,"equal"] = 1.1
    sample = pd.concat([a,b])
    buffered = choose(sample, d, "buffer")
    assert "000060" in buffered[d[1]] and "000060" not in choose(sample,d,"equal")[d[1]]
    assert "000066" not in buffered[d[1]] and "000069" not in buffered[d[1]]
    assert len(buffered[d[1]])==30 and buffered[d[2]]=={}
    assert buffered==choose(sample,d,"stress")

