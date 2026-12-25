"""Synthetic inventory reconstructions only."""
import pandas as pd
import pytest

from scripts.r3_execution import replay
from scripts.r20_positions import held


def market():
    days = pd.to_datetime(["2023-12-29","2024-01-30","2024-01-31","2024-02-29","2024-03-01"])
    idx = pd.MultiIndex.from_product([days,["000001","600000"]],names=["date","code"])
    x = pd.DataFrame(dict(open=10.,close=10.,factor=1.,amount=1e8,st=False,
                          tradable=True,delisted=False),index=idx)
    return days,x


def test_partial_and_rejected_fills_then_split_and_exit():
    d,x = market()
    x.loc[(d[0],"000001"),"amount"] = 1.2e6
    x.loc[(d[1],"600000"),"open"] = 11.
    x.loc[d[2],"tradable"] = False
    x.loc[(d[3],"000001"),["factor","open","close"]] = [2.,5.,5.]
    book,orders = replay(x,{d[0]:{"000001":.5,"600000":.5},d[2]:{}},20000)
    assert orders.status.tolist()[:2]==["partial","limit_up"]
    assert held(x,book,orders)=={d[0]:set(),d[2]:{"000001"},d[3]:set(),d[4]:set()}


@pytest.mark.parametrize("col",["positions","cash"])
def test_non_month_end_tampering(col):
    d,x = market()
    book,orders = replay(x,{d[0]:{"000001":.5}})
    book.loc[d[1],col] += 1
    with pytest.raises(AssertionError):
        held(x,book,orders)
