import numpy as np
import pandas as pd
import pytest

from scripts.r5_liquidity import analyze, FIELDS


def pool():
    return pd.DataFrame(dict(code=list("abcdefgh"),band="200-500",sector=list("AAAABBBC"),
        date=pd.Timestamp("2025-12-31"),month=pd.Timestamp("2026-01-30"),new_profit=2.,
        new_book=10.,new_cash=3.,adv=[1,2,3,4,6,7,8,1000],impact=[9,7,5,4,6,3,1,0],
        mv=[8,5,3,7,5,5,3,100],vol=[1,2,2,1,5,5,4,2],gain=[.1,.2,.3,.4,-.6,-.5,-.4,-1]))


def test_signs_industry_offsets_singletons_and_partial_correlation():
    x = pool()
    row = analyze(x).iloc[0]
    assert row.names==7
    np.testing.assert_allclose(row[FIELDS].astype(float),1)
    reverse = analyze(x.assign(gain=-x.gain)).iloc[0]
    np.testing.assert_allclose(reverse[FIELDS].astype(float),-1)


def test_exact_control_and_constant_outcome_have_undefined_correlations():
    x = pool()
    row = analyze(x.assign(mv=x.adv)).iloc[0]
    assert row.liquidity==pytest.approx(1)
    assert np.isnan(row.partial_liquidity)
    assert analyze(x.assign(gain=0.))[FIELDS].isna().all().all()
    assert analyze(x.iloc[:1])[FIELDS].isna().all().all()


def test_no_cross_month_pooling_or_same_month_labels():
    x = pool()
    later = x.assign(date=x.month,month=pd.Timestamp("2026-02-27"),gain=-x.gain)
    result = analyze(pd.concat([later,x]))
    np.testing.assert_allclose(result.partial_adv,[1,-1])
    with pytest.raises(ValueError,match="invalid"):
        analyze(x.assign(month=x.date))
