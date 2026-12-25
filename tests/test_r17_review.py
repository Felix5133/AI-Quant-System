import numpy as np
import pandas as pd
import pytest

from scripts.r17_compare import compare
from scripts.r17_review import match


def example():
    x = pd.DataFrame(dict(code=["A"],date=pd.Timestamp("2024-05-01"),
        new_report_date=pd.Timestamp("2023-06-30"),new_book=10.,
        new_report_date_known=pd.Timestamp("2024-04-01")))
    filings = pd.DataFrame(dict(code="A",book=[15.,np.nan,99.],
        report_date=pd.to_datetime(["2023-09-30","2023-12-31","2024-03-31"]),
        available_date=pd.to_datetime(["2024-04-28","2024-04-01","2024-05-01"])))
    return x,filings


@pytest.mark.parametrize("invalid",[np.nan,0.,-1.,np.inf])
def test_newest_missing_separates_original_fallback_from_latest_valid(invalid):
    x,filings = example()
    filings.loc[1,"book"] = invalid
    result = match(x,filings)
    assert result.single.item()==10 and result.valid.item()==15
    assert not result.single_used.item() and result.valid_used.item()
    assert result.valid_known.item()==pd.Timestamp("2024-04-28")
    filings.loc[2,"book"] = 1000
    pd.testing.assert_frame_equal(match(x,filings),result)


def test_period_takes_precedence_and_duplicated_versions_fail():
    x,filings = example()
    filings.loc[1,"book"] = 20.
    result = match(x,filings)
    assert result.single.item()==result.valid.item()==20.
    with pytest.raises(ValueError):
        match(x,pd.concat([filings,filings]))


def test_reference_has_no_cross_date_fill_and_no_nonpositive_pb():
    x = pd.DataFrame(dict(code=list("ABCD"),date=1,sector="X",mv=100.,new_book=50.,single=50.,valid=50.))
    ref = pd.DataFrame(dict(code=list("ABCD"),date=[1,1,1,2],pb=[2.,-1.,np.inf,2.]))
    report = compare(x,ref,"external")
    assert report.n.eq(4).all() and report.observed.eq(1).all()
    assert report.median_abs_relative.eq(0).all() and report.rank_corr.isna().all()


def test_sector_rank_compares_only_the_shared_industry_members():
    books = [1.,2.,3.,4.,5.]
    x = pd.DataFrame(dict(code=list("ABCDE"),date=1,sector=list("XXYYZ"),mv=10.,
                          new_book=books,single=books,valid=books))
    ref = x[["date","code"]].assign(pb=[5.,10.,2.5,10./3,2.])
    report = compare(x,ref,"external")
    assert report.peers.eq(4).all()
    np.testing.assert_allclose(report.sector_corr,-1.)
    assert report.rank_corr.gt(0).all()
