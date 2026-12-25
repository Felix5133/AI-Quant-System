import numpy as np
import pandas as pd
import pytest

from quant.paper import replay, Session


@pytest.fixture
def sample():
    idx = pd.date_range("2025-01-01", periods=48, freq="1h", tz="UTC")
    frame = pd.DataFrame(dict(open=100., close=100., volume=10000.,
                              funding=np.where(idx.hour%8 == 0, .001, np.nan)), index=idx)
    return frame, pd.Series(1, index=idx)


def test_delayed_reversal_and_cash(sample):
    bars, signal = sample
    signal.iloc[6:] = -1
    ledger, orders = replay(bars, signal, "TEST", participation=.01)
    assert ledger.position[:9].tolist() == [0,0,10,10,10,10,10,10,-10]
    assert orders.reduce_only.tolist() == [False, True, False]
    assert (orders.signal_time < orders.submit_time).all()
    assert (orders.submit_time < orders.arrival_time).all()
    assert (orders.arrival_time < orders.fill_time).all()
    assert ledger.funding_cost.iloc[8] == 1
    assert ledger.funding_cost.iloc[16] == -1
    assert ledger.equity.iloc[8] == pytest.approx(10000 - 1 - 3*.75)
    assert np.prod(1+ledger.returns)*10000 == pytest.approx(ledger.equity.iloc[-1])


def test_limit_marketability_partial_and_cancellation(sample):
    bars, signal = sample
    bars.iloc[2,2] = 3000
    limit = pd.Series(100., index=bars.index)
    limit.iloc[0] = 99
    ledger, orders = replay(bars, signal, "TEST", limit=limit)
    assert ledger.position.iloc[2:5].tolist() == [0,3,10]
    assert orders.status.tolist() == ["CANCELED","PARTIALLY_FILLED","FILLED"]
    assert pd.isna(orders.fill_time.iloc[0])
    assert orders.filled_qty.tolist() == [0,3,7]
    assert ledger.transaction_costs.sum() == pytest.approx(.75)


def test_recovery_includes_queued_signals(sample):
    bars, signal = sample
    signal.iloc[22:] = -1
    ledger, orders = replay(bars, signal, "TEST")
    s = Session("TEST")
    first, a = s.append(bars[:23], signal[:23])
    restored = Session.restore("TEST", bars[:23], signal[:23], s.checkpoint())
    last, b = restored.append(bars[23:], signal[23:])
    pd.testing.assert_frame_equal(ledger, pd.concat([first, last]))
    pd.testing.assert_frame_equal(orders, pd.concat([a,b],ignore_index=True))
    signal.iloc[22] = 0
    with pytest.raises(ValueError, match="drift"):
        Session.restore("TEST", bars[:23], signal[:23], s.checkpoint())


@pytest.mark.parametrize("fault", ["missing", "empty", "misaligned", "infinite", "gap"])
def test_data_failure_latches(sample, fault):
    bars, signal = sample
    invalid = bars.copy()
    if fault == "missing":
        del invalid["funding"]
    elif fault == "empty":
        invalid.iloc[8,3] = np.nan
    elif fault == "misaligned":
        invalid.iloc[1,3] = 0
    elif fault == "infinite":
        invalid.iloc[0,0] = np.inf
    else:
        invalid = invalid.drop(invalid.index[1])
    s = Session("TEST")
    with pytest.raises(ValueError):
        s.append(invalid, signal.loc[invalid.index])
    with pytest.raises(RuntimeError):
        s.append(bars, signal)


def test_funding_blocks_new_risk_but_allows_reduction(sample):
    bars, signal = sample
    bars.iloc[8,3] = .21
    signal.iloc[6:] = -1
    ledger, orders = replay(bars, signal, "TEST", participation=.01)
    assert ledger.position.iloc[8] == 0
    assert orders.reason.iloc[2] == "loss_limit"
    assert ledger.position.iloc[24] == -10
    assert orders.reason.eq("loss_limit").sum() == 1
    assert ledger.risk_state.iloc[8:24].eq("loss_limit").all()


def test_drawdown_does_not_retry_across_day(sample):
    bars, signal = sample
    bars.iloc[8,3] = 1.
    signal.iloc[6:] = -1
    ledger, orders = replay(bars, signal, "TEST", participation=.01)
    assert orders.status.tolist() == ["FILLED", "FILLED", "REJECTED"]
    assert ledger.risk_state.iloc[8:].eq("loss_limit").all()
    assert ledger.position.iloc[8:].eq(0).all()


def test_reconciliation_failure_stops_session(sample, monkeypatch):
    bars, signal = sample
    s = Session("TEST")
    monkeypatch.setattr(s.book, "reconcile", lambda _: False)
    with pytest.raises(RuntimeError, match="position reconciliation"):
        s.append(bars, signal)
    assert s.book.submit("post", "TEST", 1, 100).status == "REJECTED"


def test_disconnect_requires_recovery(sample):
    bars, signal = sample
    session = Session("TEST")
    session.append(bars[:2], signal[:2])
    session.book.disconnect()
    with pytest.raises(RuntimeError, match="stopped"):
        session.append(bars[2:], signal[2:])
