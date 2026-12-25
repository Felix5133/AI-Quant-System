import numpy as np
import pandas as pd
import pytest

from scripts.r4_risk import analyze


def panel():
    frame = pd.DataFrame(index=pd.date_range("2020-01-31", periods=39, freq="BME"))
    for band, scale in [("100-200",1),("200-500",-2)]:
        x = np.linspace(-.08,.08,len(frame))*scale
        frame[band+"/pool"] = x
        frame[band+"/timely"] = .6*x+.002
        frame[band+"/retain"] = 1.2*x-.004
    return frame


def test_beta_intercept_and_relative_return_identity():
    frame = panel()
    result = analyze(frame)
    assert len(result)==12 and result.month.min()==frame.index[36]
    for row in result.itertuples():
        beta, intercept = (.6,.002) if row.rule=="timely" else (1.2,-.004)
        pool = frame.loc[row.month,row.band+"/pool"]
        assert row.beta==pytest.approx(beta)
        assert row.beta_effect==pytest.approx((beta-1)*pool)
        assert row.residual==pytest.approx(intercept)
        assert row.beta_effect+row.residual==pytest.approx(frame.loc[row.month,row.band+"/"+row.rule]-pool)


def test_beta_excludes_current_future_and_stale_months():
    frame = panel()
    frame.iloc[0,1] = .9
    frame.iloc[37:,0] = .85
    frame.iloc[37:,1] = -.65
    result = analyze(frame)
    assert result.beta.iloc[1]==pytest.approx(.6)
    assert result.beta.iloc[0]!=pytest.approx(.6)
    assert result.beta.iloc[2]!=pytest.approx(.6)


def test_reject_missing_month_flat_pool_and_invalid_return():
    frame = panel()
    for bad in [frame.drop(frame.index[8]),frame.iloc[:36],frame.iloc[::-1],
                frame.assign(**{"100-200/pool":.03}),frame.assign(**{"200-500/retain":np.nan})]:
        with pytest.raises(ValueError):
            analyze(bad)
