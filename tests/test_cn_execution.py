"""Synthetic unit fixtures only. No financial conclusions."""
import numpy as np
import pandas as pd
import pytest

from scripts.cn_execution import replay


A, B = "000001", "600000"


def fixture(n=5, start="2024-04-01"):
    days = pd.bdate_range(start, periods=n)
    idx = pd.MultiIndex.from_product([days, [A, B]], names=["date", "code"])
    return days, pd.DataFrame(dict(open=10., close=10., amount=1e8, factor=1.), index=idx)


def test_close_decision_t_plus_one_cost_and_mark():
    d, x = fixture()
    x.loc[(d[1], A), ["open", "close"]] = [10.5, 10.6]
    targets = {d[0]: {A: .5}, d[1]: {}}
    ledger, orders = replay(x, targets, 10_000)
    assert list(orders.date) == list(d[1:3])
    assert list(orders.quantity) == [500, 500]
    assert list(orders.side) == ["buy", "sell"]
    assert list(orders.stamp) == [0., 2.5]
    assert list(orders.commission) == [5., 5.]
    assert ledger.equity.iloc[1] == pytest.approx(10_050 - 5 - 5250 * .00051)
    assert ledger.equity.iloc[-1] == pytest.approx(9_750 - orders.costs.sum())
    assert ledger.equity.iloc[-1] == pytest.approx(10_000 * (1 + ledger.returns).prod())
    assert ledger.turnover.iloc[1] == pytest.approx(.525)
    _, stress = replay(x, targets, 10_000, 2)
    assert stress.stamp.equals(orders.stamp)
    assert stress.transfer.equals(orders.transfer)
    assert stress.impact.equals(2 * orders.impact)
    assert stress.commission.equals(2 * orders.commission)


@pytest.mark.parametrize("start,stamp,transfer", [
    ("2022-04-26", 5., .1), ("2022-04-27", 5., .05),
    ("2023-08-23", 5., .05), ("2023-08-24", 2.5, .05)])
def test_fee_switch_on_sell_day(start, stamp, transfer):
    d, x = fixture(start=start)
    _, orders = replay(x, {d[0]: {A: .5}, d[1]: {}}, 10_000)
    assert orders.stamp.iloc[1] == stamp
    assert orders.transfer.iloc[1] == transfer


def test_suspended_then_limit_down_cannot_fund_replacement():
    d, x = fixture()
    x["tradable"] = True
    x.loc[(d[2], A), "tradable"] = False
    x.loc[(d[3], A), "open"] = 9.
    ledger, orders = replay(x, {d[0]: {A: 1.}, d[1]: {B: 1.}}, 10_000)
    assert list(orders.status[1:5]) == ["halt", "cash", "limit_down", "cash"]
    assert list(orders.side[-2:]) == ["sell", "buy"]
    assert ledger.positions.tolist() == [0, 1, 1, 1, 1]
    assert (ledger.cash >= 0).all()


def test_limit_up_then_replaced_signal_cancels_retry():
    d, x = fixture()
    x.loc[(d[1], A), "open"] = 11.
    _, orders = replay(x, {d[0]: {A: .8}, d[1]: {}})
    assert list(orders.status) == ["limit_up"]


def test_capacity_lag_and_no_close_leak():
    d, x = fixture()
    x.loc[(d[0], A), "amount"] = 110_000.
    targets = {d[0]: {A: .8}}
    _, orders = replay(x, targets, 10_000)
    assert orders.quantity.tolist() == [100, 700]
    x.loc[(d[1], A), ["close", "amount"]] = [10.8, 240_000.]
    _, changed = replay(x, targets, 10_000)
    pd.testing.assert_frame_equal(orders.iloc[:1], changed.iloc[:1])
    assert changed.quantity.tolist() == [100, 200, 500]


def test_split_adjusts_holdings_and_order_reference_once():
    d, x = fixture()
    x.loc[(slice(d[2], None), A), ["open", "close", "factor"]] = [5., 5., 2.]
    ledger, orders = replay(x, {d[0]: {A: .5}, d[2]: {}}, 10_000)
    assert ledger.returns.iloc[2] == pytest.approx(0)
    assert orders.quantity.tolist() == [500, 1000]
    assert orders.notional.tolist() == [5000., 5000.]


def test_missing_holds_capital_then_writes_off_without_retroactive_change():
    d, x = fixture(65)
    x = x.drop(index=[(day, A) for day in d[2:]])
    targets = {d[0]: {A: .5}, d[1]: {}}
    ledger, orders = replay(x, targets, 10_000)
    prefix, _ = replay(x.loc[:d[10]], targets, 10_000)
    pd.testing.assert_frame_equal(ledger.loc[:d[10]], prefix)
    assert ledger.stale.sum() == 60
    assert ledger.writeoff.iloc[62] == 5000
    assert ledger.equity.iloc[-1] == ledger.cash.iloc[1]
    assert (orders.quantity.iloc[1:] == 0).all()


def test_explicit_delist_no_realized_sale():
    d, x = fixture()
    x["delisted"] = False
    x.loc[(d[2], A), "delisted"] = True
    ledger, orders = replay(x, {d[0]: {A: .5}, d[1]: {}}, 10_000)
    assert ledger.writeoff.iloc[2] == 5000
    assert orders.quantity.tolist() == [500, 0]


@pytest.mark.parametrize("weights", [{A: -.01}, {A: .9, B: .2}, {A: np.nan}, {"missing": .1}])
def test_invalid_targets(weights):
    d, x = fixture()
    with pytest.raises(ValueError):
        replay(x, {d[0]: weights})


def test_cash_rounding_reallocates_whole_lot():
    d, x = fixture()
    # Two equal lots barely exceed cash after fees. One can still execute.
    ledger, orders = replay(x, {d[0]: {A: .5, B: .5}}, 2_000)
    assert ledger.positions.iloc[1] == 1
    assert orders.quantity.sum() == 100
    assert ledger.cash.min() >= 0


def test_sparse_delist_flag_needs_no_future_price_or_adjustment():
    d, x = fixture()
    x["delisted"] = False
    x.loc[(d[2], A), ["open", "close", "factor", "amount"]] = np.nan
    x.loc[(d[2], A), "delisted"] = True
    ledger, orders = replay(x, {d[0]: {A: .5}, d[1]: {}}, 10_000)
    assert ledger.writeoff.iloc[2] == 5_000
    assert orders.status.tolist() == ["filled", "halt"]


def test_unsorted_panel_matches_sorted():
    d, x = fixture()
    targets = {d[0]: {A: .5}, d[2]: {B: .4}}
    for result, expected in zip(replay(x.sample(frac=1, random_state=27), targets),
                                replay(x, targets)):
        pd.testing.assert_frame_equal(result, expected)


def test_repeated_suspension_quotes_marked_stale():
    d, x = fixture(65)
    x["tradable"] = True
    x.loc[(slice(d[2], None), A), "tradable"] = False
    ledger, orders = replay(x, {d[0]: {A: .5}, d[1]: {}}, 10_000)
    assert ledger.stale.sum() == 60
    assert ledger.writeoff.iloc[62] == 5_000
    assert orders.quantity.sum() == 500


@pytest.mark.parametrize("code,start,price,st,expected", [
    ("300001", "2020-08-20", 11., False, "limit_up"),
    ("300001", "2020-08-21", 11., False, "filled"),
    ("688001", "2024-01-02", 12., False, "limit_up"),
    ("000001", "2024-01-02", 10.5, True, "limit_up")])
def test_exchange_specific_limits(code, start, price, st, expected):
    d, x = fixture(start=start)
    x = x.rename(index={A: code}, level="code")
    x["st"] = st
    x.loc[(d[1], code), "open"] = price
    _, orders = replay(x, {d[0]: {code: .5}}, 10_000)
    assert orders.status.iloc[0] == expected


def test_no_old_capacity_when_latest_trade_amount_is_invalid():
    d, x = fixture()
    x.loc[(d[1], A), "amount"] = np.nan
    _, orders = replay(x, {d[0]: {A: .5}, d[1]: {}}, 10_000)
    assert orders.status.tolist() == ["filled", "capacity", "filled"]
    assert orders.quantity.tolist() == [500, 0, 500]


def test_invalid_panel_rejected():
    _, x = fixture()
    with pytest.raises(ValueError, match="panel"):
        replay(x.reset_index(), {})
