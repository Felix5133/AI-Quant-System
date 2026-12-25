import numpy as np
import pandas as pd
import pytest

from scripts.r4_attribution import constituents, execution_days, linking
from scripts.r4_open import opening_effect


def test_overnight_uses_previous_book_not_opening_fills():
    stocks = pd.DataFrame(dict(strategy="A",date=1,actual=[.8,0],target=[0,1.],
                               move=[.1,-.05]))
    assert opening_effect(stocks).item()==pytest.approx(.13)
    assert opening_effect(stocks.assign(actual=stocks.target)).item()==0
    with pytest.raises(ValueError,match="inventory"):
        opening_effect(stocks.assign(move=np.nan))


def test_linking_reconciles_cumulative_ret_and_rejects_calendar_shift():
    net, ref = pd.Series([.2,-.1,.3]),pd.Series([-.3,.1,.4])
    factor = linking(net,ref)
    assert factor.tolist()==pytest.approx([1.54,1.68,1.08])
    assert (net-ref).dot(factor)==pytest.approx((1+net).prod()-(1+ref).prod())
    with pytest.raises(ValueError,match="misaligned"):
        linking(net,ref.iloc[::-1])


def test_neutral_selection_and_ineligible_name():
    x = pd.DataFrame(dict(date=1,month=2,code=list("abcd"),sector=list("XXYY"),
                          gain=[.1,.3,-.1,-.3]))
    picks = x.iloc[[1,2]].assign(weight=.5)
    detail = constituents(x,picks)
    assert detail.allocation.sum()==pytest.approx(0)
    assert detail.selection.sum()==pytest.approx(.1)
    with pytest.raises(ValueError,match="eligible"):
        constituents(x,picks.assign(code=["b","z"]))


def test_first_two_sessions_skip_fee_double_count_and_keep_initial_capital():
    days = pd.to_datetime(["2025-12-31","2026-01-05","2026-01-06"])
    stocks = pd.DataFrame(dict(weight=[.5,.5],code=["A","B"],date=days[0],month=days[-1]))
    marks = pd.DataFrame(dict(A=[10.,12.,11.],B=[10.,10.,10.]),index=days)
    ledger = pd.DataFrame(dict(date=days,equity=[100.,99.,94.],costs=[0.,1.,0.]))
    f = pd.DataFrame(dict(implementation=[-.1]),index=days[-1:])
    out = execution_days(stocks,ledger,marks,f)
    np.testing.assert_allclose(out.iloc[0],[-.1,0,0],atol=1e-12)
    with pytest.raises(ValueError,match="holding month"):
        execution_days(stocks.assign(date=days[1]),ledger,marks,f)
