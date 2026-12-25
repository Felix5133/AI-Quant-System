"""Synthetic first-close accounting and valuation ranks."""
import pandas as pd
import pytest

from scripts.r24_exposure import exposure


def sample():
    days = pd.to_datetime(["2019-12-31","2020-01-02","2020-01-31","2020-02-03"])
    index = pd.MultiIndex.from_product([days,list("ABZ")],names=["date","code"])
    panel = pd.DataFrame(dict(close=10.,factor=1.,tradable=True,delisted=False),index=index)
    book = pd.DataFrame(dict(equity=100.,cash=[100.,50.,50.,50.]),index=days)
    log = pd.DataFrame(dict(date=days[1],code=list("ABZ"),quantity=[3,1,1],side="buy"))
    x = pd.DataFrame(dict(date=days[[0,2]].repeat(4),code=list("ABCD")*2,sector="s",
                          new_profit=[4,1,2,3,1,4,2,3],new_book=[4,1,2,3,1,4,2,3],mv=10.))
    return panel,book,log,x


def test_prior_ranks_matched_weights_and_cash_exclusion():
    result = exposure(*sample())
    assert result.date.tolist()==list(pd.to_datetime(["2020-01-02","2020-02-03"]))
    assert result.coverage.tolist()==pytest.approx([.8,.8])
    assert result.value.tolist()==pytest.approx([.1875,-.1875])
    assert result.double_top.tolist()==pytest.approx([.75,.25])


def test_tied_upper_boundary_is_not_double_top():
    panel,book,log,x = sample()
    x.loc[x.code=="D","new_book"] = 4
    row = exposure(panel,book,log,x).iloc[0]
    assert row.double_top==0
    assert row.bp==pytest.approx(.75*.25-.25*.375)


def test_missing_signal_or_unmatched_inventory_is_not_zero_tilt():
    panel,book,log,x = sample()
    with pytest.raises(ValueError,match="misaligned"):
        exposure(panel,book,log,x.iloc[:4])
    with pytest.raises(ValueError,match="matched"):
        exposure(panel,book,log,x[x.code.isin(["C","D"])])
