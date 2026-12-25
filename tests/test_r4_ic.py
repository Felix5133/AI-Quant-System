import numpy as np
import pandas as pd
import pytest

from scripts.r4_ic import analyze


def panel():
    return pd.DataFrame(dict(date=pd.Timestamp("2026-01-30"),month=pd.Timestamp("2026-02-27"),
        code=list("abcdef"), band="100-200", sector=list("AABBBC"), vol=[2,1,5,4,3,0],
        new_profit=[2,1,5,4,3,0],new_book=10.,new_cash=10.,mv=20.,adv=[1,2,3,4,5,6],
        impact=1.,gain=[.4,.5,-.5,-.4,-.3,-1]))


def test_industry_offsets_singletons_and_undefined_quality():
    x = panel()
    row = analyze(x).iloc[0]
    assert (row.names,row.sectors)==(5,2)
    assert row.low_vol==pytest.approx(1)
    assert row.value==pytest.approx(-1)
    assert row.liquidity==pytest.approx(1)
    assert row.combo==pytest.approx(1)
    assert np.isnan(row.quality)
    pd.testing.assert_frame_equal(analyze(x),analyze(x.iloc[:5].sample(frac=1,random_state=2)))


def test_undefined_month_preserved_and_future_month_separate():
    x = panel()
    future = x.assign(date=x.month,month=pd.Timestamp("2026-03-31"),gain=0.)
    rows = analyze(pd.concat([future,x]))
    assert rows.low_vol.iloc[0]==pytest.approx(1)
    assert np.isnan(rows.low_vol.iloc[1])
    assert analyze(x.iloc[:1]).names.item()==0


def test_bad_timing_duplicate_name_and_invalid_label():
    x = panel()
    for bad in [x.assign(month=x.date),pd.concat([x,x]),x.assign(gain=np.inf)]:
        with pytest.raises(ValueError,match="invalid"):
            analyze(bad)
