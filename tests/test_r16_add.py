import numpy as np
import pandas as pd
import pytest

from scripts.r16_add import factors, diagnostics, scores, FACTORS


def fixture():
    dates = pd.date_range("2020-01-01", periods=25)
    prices = pd.DataFrame({"A":np.arange(10.,35.),"B":10.}, index=dates)
    sample = pd.DataFrame(dict(code=["A","B"], date=dates[20], new_report_date_known=dates[0],
                               new_book=[20.,50.],mv=100.))
    return sample,prices


def test_signal_includes_today_but_never_tomorrow():
    sample,prices = fixture()
    result = factors(sample,prices)
    np.testing.assert_allclose(result.iloc[0],[-2.,-.1,.2])
    prices.iloc[21:] *= 100
    pd.testing.assert_frame_equal(factors(sample,prices),result)
    prices.iloc[20,0] = 60.
    assert factors(sample,prices).at[0,"low_max"] == pytest.approx(1-60/29)


def test_halt_does_not_create_fake_daily_returns():
    sample,prices = fixture()
    prices.iloc[3,0] = np.nan
    result = factors(sample,prices)
    assert result.iloc[0,:2].isna().all()
    assert result.iloc[1].notna().all()
    assert result.at[0,"book_price"] == .2


def test_same_day_financials_and_truncated_warmup_fail_closed():
    sample,prices = fixture()
    with pytest.raises(ValueError):
        factors(sample.assign(new_report_date_known=sample.date),prices)
    with pytest.raises(ValueError):
        factors(sample,prices.iloc[1:])


def test_new_score_preserves_original_eighty_twenty_and_missing_neutrality():
    x,_ = fixture()
    x = x.assign(vol=[1.,2.],new_profit=[1.,5.],new_cash=[1.,10.],
                 sector="X",band="100-200")
    raw = pd.DataFrame({k:[np.nan,1.] for k in FACTORS})
    result = scores(x,"100-200",raw)
    np.testing.assert_allclose(result.base,[.9,.6])
    np.testing.assert_allclose(result.reversal,[.92,.68])
    with pytest.raises(ValueError):
        scores(x,"200-500",raw)


def test_ic_excludes_singletons_and_unavailable_without_imputation():
    x = pd.DataFrame({k:[1.,2.,np.nan,4.] for k in FACTORS})
    x = x.assign(band="100-200",month=1,code=list("abcd"),sector=list("XXXY"),
                 base=[1.,2.,3.,4.],low_vol=[2.,1.,3.,4.],gain=[-1.,1.,2.,4.])
    report = diagnostics(x)
    assert report.names.eq(2).all() and report.coverage.eq(.75).all()
    np.testing.assert_allclose(report.rank_ic,1.)
    np.testing.assert_allclose(report.vol_corr,-1.)
