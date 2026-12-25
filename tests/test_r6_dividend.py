import numpy as np
import pandas as pd
import pytest

from scripts.r6_dividend import events, trailing


def example():
    return pd.DataFrame(dict(SECUCODE="600001.SH",NOTICE_DATE=["2024-06-05","2024-08-05"],
        EX_DIVIDEND_DATE=["2024-06-12","2024-08-12"],REPORT_DATE=["2023-12-31","2024-06-30"],
        ASSIGN_PROGRESS="实施分配",PRETAX_BONUS_RMB=[2.,3.],BONUS_IT_RATIO=[None,5.],
        BONUS_RATIO=[np.nan,np.nan],IT_RATIO=[None,5.]))


def signals(*days):
    return pd.DataFrame(dict(code="600001",date=pd.to_datetime(list(days)),close=10.),
                        index=[10+i for i in range(len(days))])


IPO=pd.Series({"600001":pd.Timestamp("2010-01-01")})


def test_cash_is_not_counted_on_ex_date_and_prior_units_are_restated():
    x=signals("2024-06-12","2024-06-13","2024-08-12","2024-08-13","2025-06-12","2025-06-13")
    values=trailing(x,events(example()),IPO)
    assert values.index.equals(x.index)
    np.testing.assert_allclose(values,[0,.02,.02/1.5,.05/1.5,.05/1.5,.03/1.5])


def test_late_notice_and_future_revision_do_not_enter_earlier_signal():
    z=example()
    z.loc[0,"NOTICE_DATE"]="2024-06-14"
    x=signals("2024-06-13","2024-06-14","2024-06-15")
    np.testing.assert_allclose(trailing(x,events(z),IPO),[0,0,.02])
    z.loc[1,"PRETAX_BONUS_RMB"]=1000
    np.testing.assert_allclose(trailing(x,events(z),IPO),[0,0,.02])


def test_pure_stock_dividend_dilutes_prior_cash():
    z=example()
    z.loc[1,"PRETAX_BONUS_RMB"]=np.nan
    assert trailing(signals("2024-09-01"),events(z),IPO).item()==pytest.approx(.02/1.5)


def test_coverage_incomplete_or_unlisted_is_unknown_not_zero():
    dates=signals("2019-01-01","2021-01-01","2026-11-01")
    assert trailing(dates,events(example()),IPO).isna().tolist()==[True,False,True]
    assert trailing(dates,events(example()),IPO+pd.DateOffset(years=11)).isna().all()
    assert trailing(dates,events(example()),IPO.iloc[:0]).isna().all()


def test_duplicate_and_missing_amounts_are_rejected():
    z=example()
    with pytest.raises(ValueError):
        events(pd.concat([z,z]))
    z.loc[0,"PRETAX_BONUS_RMB"]=np.nan
    with pytest.raises(ValueError):
        events(z)


def test_two_cash_reports_same_ex_date_add():
    z=example()
    z.loc[1,["EX_DIVIDEND_DATE","REPORT_DATE","NOTICE_DATE","BONUS_IT_RATIO","IT_RATIO"]]=[
        "2024-06-12","2024-03-31","2024-06-05",None,None]
    assert trailing(signals("2024-06-13"),events(z),IPO).item()==pytest.approx(.05)
