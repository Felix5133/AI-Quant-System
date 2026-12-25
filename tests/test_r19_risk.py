import numpy as np
import pandas as pd
import pytest

from scripts.r19_risk import factors


def inputs():
    p = pd.DataFrame({"a":np.full(62,100.)},index=pd.bdate_range("2020-01-01",periods=62))
    return pd.DataFrame(dict(code=["a"],date=[p.index[-2]])),p,p.copy(),p*0


def test_signal_boundary_and_risks():
    x,p,a,g = inputs()
    p.iloc[1] = 90
    p.iloc[60] = 80
    a.iloc[59] = 200
    g.iloc[41] = -.15
    g.iloc[40] = .3
    y = factors(x,p,a,g)
    assert y.downside[0]==pytest.approx(np.sqrt(.05/60))
    assert y.expansion[0]==pytest.approx(np.std([-.2]+[0]*19)/np.std([-.1,1/9]+[0]*38))
    assert y.gap[0]==.15
    assert y.unstable[0]==pytest.approx(np.std([200]+[100]*19)/105)
    for z in (p,a,g):
        z.iloc[-1] = 1e6
    pd.testing.assert_frame_equal(y,factors(x,p,a,g))


def test_zero_variance_and_missing():
    x,p,a,g = inputs()
    assert np.isnan(factors(x,p,a,g).expansion[0])
    p.iloc[15] = np.nan
    a.iloc[60] = 0
    y = factors(x,p,a,g)
    assert y.isna().iloc[0].tolist()==[True,True,False,True]
    with pytest.raises(ValueError,match="misaligned"):
        factors(x,p,a,g.iloc[::-1])
