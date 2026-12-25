"""Synthetic risk scenarios only."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
import pytest

from quant.risk import PaperBook, guard


def test_correlation_and_tails():
    history = pd.DataFrame(np.tile([-.1, .1], (5, 50)).T)
    safe, report = guard(history, pd.Series([.3]*5), 100, 100, 100)
    assert {"correlation", "volatility", "tail", "gross", "concentration"} <= set(report["reasons"])
    assert report["annual_vol"] == pytest.approx(.15)
    assert report["var"] == pytest.approx(.1 * safe.sum())
    assert report["cvar"] == pytest.approx(report["var"])
    assert safe.sum() <= .4
    json.dumps(report, allow_nan=False)


def test_fractional_tail():
    x = pd.DataFrame({"a": [-.002, -.001]+[0.]*58})
    w, report = guard(x, pd.Series({"a": .2}), 100, 100, 100)
    assert report["var"] == pytest.approx(.0002)
    assert report["cvar"] == pytest.approx(.0005/1.5)
    assert w.a == .2


def test_stress_and_loss():
    x = pd.DataFrame(np.random.default_rng(1).normal(0, .001, (100, 5)))
    w = pd.Series([.2]*5)
    safe, report = guard(x, w, 100, 100, 100)
    assert report["stress"] == pytest.approx(.08)
    assert safe.sum() == pytest.approx(.8)
    for state in [(98,100,100), (90,100,90), (np.nan,100,100)]:
        assert guard(x, w, *state)[0].sum() == 0
    x.iloc[5,1] = np.inf
    assert guard(x, w, 100, 100, 100)[0].sum() == 0


def test_atomic_reservations_and_trade_retries():
    b = PaperBook(1000)
    with ThreadPoolExecutor(max_workers=12) as pool:
        orders = list(pool.map(lambda i: b.submit(str(i), "BTC", 1, 100), range(60)))
        accepted = [o for o in orders if o.status == "NEW"]
        assert len(accepted) == 2
        key = accepted[0].key
        fills = list(pool.map(lambda _: b.fill(key,"t",.5,100), range(60)))
        assert all(o.status == "PARTIALLY_FILLED" for o in fills)
    assert b.positions == {"BTC": .5}
    assert b.equity == pytest.approx(1000-.0375)
    assert b.submit(key,"BTC",1,100).filled == .5
    with pytest.raises(ValueError):
        b.submit(key, "BTC", 2, 100)
    with pytest.raises(ValueError):
        b.fill(key,"t",.4,100)
    assert b.submit("more","BTC",1,100).reason == "position"
    assert b.cancel(key).status == "CANCELED"
    with pytest.raises(ValueError):
        b.fill(key, "late", .5, 100)


def test_gross_limit_and_price_jump():
    b = PaperBook(1000)
    for symbol in "ABCD":
        b.submit(symbol, symbol, 1, 250)
    assert b.submit("e","E",1,10).reason == "gross"
    assert b.fill("A","gap",1,300).status == "CANCELED"
    assert not b.positions


def test_reduce_only_and_fee():
    b = PaperBook(1000)
    b.submit("1","BTC",-2,100)
    b.fill("1","a",2,100)
    b.mark("BTC",120)
    assert b.submit("2","BTC",1,120).reason == "loss_limit"
    assert b.submit("3","BTC",-1,120,True).reason == "reduce_only"
    assert b.submit("4","BTC",1,120,True).status == "NEW"
    assert b.submit("5","BTC",2,120,True).reason == "reduce_only"
    b.fill("4","b",1,120)
    assert b.positions == {"BTC": -1}
    assert b.equity == pytest.approx(960-320*.00075)


def test_fail_closed():
    b = PaperBook(1000)
    b.submit("a","ETH",1,100)
    b.disconnect()
    assert b.cancel("a").status == "CANCELED"
    assert b.submit("b","ETH",1,100).status == "REJECTED"
    assert not b.reconcile({"ETH":1})
    assert b.submit("c","ETH",1,100).status == "REJECTED"
    assert b.reconcile({})
    assert b.submit("d","ETH",1,100).status == "NEW"
    b.halt()
    assert b.reconcile({})
    assert b.submit("e","ETH",1,100).status == "REJECTED"


@pytest.mark.parametrize("price", [0, -1, np.inf, np.nan, True])
def test_bad_prices(price):
    with pytest.raises(ValueError):
        PaperBook(1000).submit("id","BTC",1,price)


def test_daily_loss_latches_until_new_day():
    b = PaperBook(1000)
    b.submit("a","BTC",-2,100)
    b.fill("a","1",2,100)
    b.submit("pending","ETH",1,50)
    b.mark("BTC",110)
    b.mark("BTC",100)
    assert b.submit("b","ETH",1,50).reason == "loss_limit"
    assert b.submit("pending","ETH",1,50).status == "CANCELED"
    b.new_day()
    assert b.submit("c","ETH",1,50).status == "NEW"


def test_drawdown_latches_across_days():
    b = PaperBook(1000)
    b.submit("a","BTC",-2,100)
    b.fill("a","1",2,100)
    b.mark("BTC",150)
    b.mark("BTC",100)
    b.new_day()
    assert b.submit("b","ETH",1,50).reason == "loss_limit"
    assert b.submit("reduce","BTC",2,100,True).status == "NEW"


def test_fill_rechecks_fee_adjusted_equity():
    b = PaperBook(1000)
    b.submit("id","ETH",1,250)
    assert b.fill("id","1",1,250).status == "CANCELED"
    assert b.positions == {}
