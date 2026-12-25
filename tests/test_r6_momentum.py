import pandas as pd
import pytest

from scripts.r6_momentum import _measure


def fixture():
    ends = pd.date_range("2019-06-28",periods=8,freq="BME")
    quotes = pd.DataFrame(dict(close=[10.,10.,11.,11.,11.,6.,100.,200.],
                          factor=[1.,1.,1.,1.,1.,2.,2.,2.],tradable=True),
                          index=pd.MultiIndex.from_product([ends,["a"]],names=["date","code"]))
    sample = pd.DataFrame(dict(date=[ends[6],ends[5]],code="a"),index=[17,3])
    return sample,quotes,ends


def test_prior_month_end_adjustment_and_no_future_information():
    sample,q,ends = fixture()
    result = _measure(sample,q,ends)
    assert result.index.equals(sample.index)
    assert result.loc[17]==pytest.approx(.2)
    assert pd.isna(result.loc[3])
    q.loc[ends[6]:,"close"]=1.
    pd.testing.assert_series_equal(_measure(sample,q,ends),result)


@pytest.mark.parametrize("i",[0,5])
def test_missing_or_halted_month_end_never_replaced(i):
    sample,q,ends = fixture()
    q.loc[(ends[i],"a"),"tradable"]=False
    assert _measure(sample,q,ends).isna().all()
    assert _measure(sample,q.drop((ends[i],"a")),ends).isna().all()


def test_ambiguous_or_invalid_price_rejected():
    sample,q,ends = fixture()
    with pytest.raises(ValueError,match="duplicate"):
        _measure(sample,pd.concat([q,q]),ends)
    with pytest.raises(ValueError,match="invalid adjusted"):
        _measure(sample,q.assign(factor=0.),ends)
