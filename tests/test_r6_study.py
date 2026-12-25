import numpy as np
import pandas as pd
import pytest

from scripts.r6_study import pct, plans, scores, BANDS
from scripts.r3_study import choose


def sample():
    ids = np.arange(80)
    return pd.DataFrame(dict(date=pd.Timestamp("2020-03-31"),code=[str(i) for i in ids],
        sector=np.where(ids<32,"X","Y"),vol=ids+1,adv=ids+1,impact=1.,new_profit=ids%7,
        new_book=1.,new_cash=ids%3,mv=10.,growth=np.nan,momentum=ids,dividend=ids/100))


def test_missing_never_ranked_as_zero():
    x=sample().iloc[:4]
    values=pd.Series([1.,2.,3.,np.nan])
    np.testing.assert_allclose(pct(x,values),[1/3,2/3,1.,2/3])
    assert pct(x,x.growth).eq(.5).all()
    with pytest.raises(ValueError):
        pct(x,values.fillna(np.inf))


@pytest.mark.parametrize("band",BANDS)
def test_frozen_baseline_and_future_invariance(band):
    a=sample()
    b=a.assign(date=pd.Timestamp("2020-04-30"),vol=1/a.vol,growth=a.vol)
    combined=pd.concat([a,b],ignore_index=True)
    both=plans(combined,scores(combined,band))
    assert both["original"]==choose(combined,band,"timely")
    for key,plan in plans(a,scores(a,band)).items():
        d=a.date.iloc[0]
        assert plan[d]==both[key][d]
        assert sum(w for c,w in plan[d].items() if int(c)<32)==pytest.approx(.4)


def test_removing_liquidity_changes_only_original_in_large_band():
    x=sample()
    before=scores(x,BANDS[1])
    after=scores(x.assign(adv=1/x.adv),BANDS[1])
    assert not before.original.equals(after.original)
    pd.testing.assert_frame_equal(before.drop(columns="original"),after.drop(columns="original"))
