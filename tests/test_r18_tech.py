import numpy as np
import pandas as pd
import pytest

from scripts.r18_tech import factors


def inputs():
    days = pd.bdate_range("2020-01-01",periods=61)
    p = pd.DataFrame(dict(up=np.arange(1.,62.),down=np.arange(61.,0.,-1),flat=10.),index=days)
    x = pd.DataFrame(dict(code=p.columns,date=days[-2]),index=[5,7,9])
    return x,p,p*0+1


def test_directions_and_future():
    x,p,a = inputs()
    y = factors(x,p,a)
    np.testing.assert_allclose(y.oversold,[-100,0,-50])
    np.testing.assert_allclose(y.pressure,[1,-1,0])
    np.testing.assert_allclose(y.resilience,[0,2/61-1,0])
    assert y.trend[5] == pytest.approx(50.5/30.5-1)
    p.iloc[-1] = a.iloc[-1] = 1e10
    pd.testing.assert_frame_equal(factors(x,p*2,a*3),y)


def test_independent_windows():
    x,p,a = inputs()
    p.iloc[0,0] = p.iloc[42,1] = np.nan
    a.iloc[59,2] = 0
    y = factors(x,p,a)
    assert y.trend.isna().tolist()==[True,True,False]
    assert y.resilience.isna().equals(y.trend.isna())
    assert y.oversold.notna().all()
    assert y.pressure.isna().tolist()==[False,True,True]


def test_weighted_amount_and_peak():
    x,p,a = inputs()
    p.iloc[58,2] = 20
    a.iloc[59,2] = 3
    y = factors(x,p,a)
    assert y.pressure[9] == pytest.approx(-2/22)
    assert y.resilience[9] == -.5
    assert y.oversold[9] == -50


def test_reject_bad_input():
    x,p,a = inputs()
    with pytest.raises(ValueError,match="misaligned"):
        factors(x,p,a.iloc[::-1])
    with pytest.raises(ValueError,match="warm-up"):
        factors(x,p.iloc[1:],a.iloc[1:])
    p.iloc[59,1] = 0
    with pytest.raises(ValueError,match="invalid"):
        factors(x,p,a)
