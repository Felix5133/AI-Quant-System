"""Synthetic fixtures for cash-flow and timing checks only."""
import json

import numpy as np
import pandas as pd
import pytest

from quant.engine import run


@pytest.fixture
def sample():
    idx = pd.date_range("2025-01-01", periods=6, freq="1h", tz="UTC")
    bars = pd.DataFrame(dict(open=[100, 100, 100, 110, 120, 105],
                             close=[100, 100, 101, 112, 111, 100],
                             funding=[np.nan, np.nan, .1, .01, .01, .01]), index=idx)
    return bars, pd.Series([1, 1, -1, -1, 0, 0], index=idx)


def test_cashflows(sample):
    ledger, stats = run(*sample)
    assert ledger.position.tolist() == [0, 0, 1, 1, -1, -1]
    assert ledger.funding_cost.tolist() == pytest.approx([0, 0, 0, 1.1, 1.2, -1.05])
    assert ledger.terminal_delta.iloc[-1] == 1
    assert ledger.gross_pnl.tolist() == [0, 0, 1, 11, 17, 11]
    cost = (100 + 2 * 120 + 100) * .00075
    assert stats["transaction_costs"] == pytest.approx(cost)
    assert stats["trade_count"] == 2
    assert stats["average_holding_hours"] == 2
    assert stats["expectancy"] == pytest.approx((40 - 1.25 - cost) / 2)
    assert stats["total_return"] == pytest.approx((40 - 1.25 - cost) / 100)
    json.dumps(stats, allow_nan=False)


def test_unchanged_history(sample):
    bars, signal = sample
    original, _ = run(bars, signal)
    signal.iloc[2:] = 0
    bars.iloc[4:] *= 2
    changed, _ = run(bars, signal)
    pd.testing.assert_frame_equal(original.iloc[:4, 1:], changed.iloc[:4, 1:])


def test_flat(sample):
    bars, signal = sample
    _, stats = run(bars, signal * 0)
    assert stats["trade_count"] == stats["total_return"] == 0
    assert stats["sharpe"] is None
    json.dumps(stats, allow_nan=False)


@pytest.mark.parametrize("freq", ["15min", "1h", "4h"])
def test_trade_and_equity_reconciliation(freq):
    rng = np.random.default_rng(42)
    index = pd.date_range("2025-01-01", periods=120, freq=freq, tz="UTC")
    bars = pd.DataFrame({"open": rng.uniform(99, 101, len(index)),
                         "close": rng.uniform(99, 101, len(index)),
                         "funding": rng.normal(0, .001, len(index))}, index=index)
    signal = pd.Series(rng.integers(-1, 2, len(index)), index=index)
    ledger, stats = run(bars, signal)
    assert stats["expectancy"] * stats["trade_count"] == pytest.approx(ledger.net_pnl.sum())
    assert (ledger.returns + 1).prod() - 1 == pytest.approx(stats["total_return"])
    assert ledger.quantity_delta.sum() + ledger.terminal_delta.sum() == 0
    assert run(bars, signal)[1] == stats


def test_reject_invalid(sample):
    bars, signal = sample
    with pytest.raises(ValueError):
        run(bars, signal[::-1])
    with pytest.raises(ValueError):
        run(bars, signal, fee_bps=-1)
    with pytest.raises(ValueError):
        run(bars.drop(bars.index[2]), signal.drop(signal.index[2]))
    bars["open"] = np.inf
    with pytest.raises(ValueError):
        run(bars, signal)
