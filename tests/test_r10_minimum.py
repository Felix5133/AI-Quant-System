import pandas as pd
import pytest

from scripts.r10_minimum import attribute, classify


def test_month_end_fill_still_uses_prior_target_and_new_signal_is_next_day():
    days = pd.to_datetime(["2019-12-31", "2020-01-31", "2020-02-03", "2020-02-28"])
    targets = pd.DataFrame(dict(date=days[[0, 0, 1, 1]], code=list("ABAC"), weight=.5))
    orders = pd.DataFrame(dict(date=days[[1, 2, 2, 2]], signal_date=days[[0, 1, 1, 1]],
                               code=list("AABC")))
    assert classify(targets, orders, days).tolist() == ["added", "retained", "exit", "added"]
    orders.loc[0, "signal_date"] = days[1]
    with pytest.raises(ValueError, match="sequence"):
        classify(targets, orders, days)


def test_rejection_and_one_partial_fill_do_not_make_a_split():
    orders = pd.DataFrame(dict(date=[1, 2, 3], code="x", quantity=[0, 100, 0],
        status=["cash", "partial", "halt"], notional=[0., 1000., 0.], commission=[0., 5., 0.],
        signal_date=0, side="buy", intent="retained"))
    row = attribute(orders).iloc[0]
    assert row.fills == 1 and not row.split and not row.single_complete
    assert row.complete_premium == row.split_extra == 0
    assert row.single_charge == pytest.approx(4.7)


def test_split_floor_and_group_floor_do_not_double_count_or_cross_signals():
    orders = pd.DataFrame(dict(date=[1, 2, 4], code="x", quantity=100,
        status=["partial", "filled", "filled"], notional=[4000., 6000., 10000.],
        commission=5., signal_date=[0, 0, 3], side="buy", intent="retained"))
    groups = attribute(orders.iloc[::-1])
    assert groups.single_charge.tolist() == pytest.approx([2., 2.])
    assert groups.split_extra.tolist() == pytest.approx([5., 0.])
    assert groups.complete_premium.tolist() == pytest.approx([0., 2.])
    assert groups.premium.sum() == pytest.approx(9.)
    with pytest.raises(ValueError, match="invalid fills"):
        attribute(pd.concat([orders, orders]))
