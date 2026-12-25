import numpy as np
import pandas as pd
import pytest

from scripts.r9_cost import breakdown, changed_days, fees


def test_fixed_fills_only_charge_increment_once():
    result = breakdown(120., 114., 6., capital=100.)
    assert result["residual"] == 0
    assert result["static"] == pytest.approx(1.14**(1/6)-1)
    actual = breakdown(120., 110., 6., capital=100.)
    assert actual["residual"] < 0
    assert actual["direct"] + actual["residual"] == pytest.approx(actual["replay"]-actual["normal"])


@pytest.mark.parametrize("extra", [np.nan, -1, 120])
def test_invalid_increment(extra):
    with pytest.raises(ValueError):
        breakdown(120, 110, extra)


def test_equal_total_quantity_can_mask_different_stocks_and_sides():
    a = pd.DataFrame(dict(date=[1, 2, 3, 4], quantity=[10, 10, 0, 0],
                          code="x", side="buy"))
    b = a.copy()
    b.loc[0, "code"] = "y"
    b.loc[1, "side"] = "sell"
    b.loc[2, "quantity"] = 10
    assert changed_days(a, b) == (3, 3)
    assert changed_days(a, a) == (0, 2)


def test_no_minimum_on_rejected_order_and_tax_does_not_double():
    orders = pd.DataFrame(dict(date=[1, 1, 2], side="sell", quantity=[100, 0, 2000],
        notional=[1000., 0., 20000.], commission=[10., 0., 12.], impact=[1., 0., 20.],
        stamp=[1., 0., 20.], transfer=[.02, 0., .4], costs=[12.02, 0., 52.4]))
    ledger = pd.DataFrame(dict(costs=[12.02, 52.4, 0.]), index=[1, 2, 3])
    floor, extra = fees(orders, ledger, 2)
    assert floor.tolist() == [4.7, 0., 0.]
    assert extra.tolist() == [11., 32., 0.]
    with pytest.raises(AssertionError):
        fees(orders, ledger.assign(costs=0.), 2)
    with pytest.raises(ValueError):
        fees(orders.assign(quantity=0), ledger, 2)
