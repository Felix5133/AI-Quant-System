"""Synthetic inputs exercise registration, chronology and reproducibility."""
import json

import numpy as np
import pandas as pd
import pytest

from quant import optimize


@pytest.fixture
def sample():
    idx = pd.date_range("2025-01-01", periods=1440, freq="1h", tz="UTC")
    prices = 100 + np.random.default_rng(84).normal(size=len(idx)).cumsum()*.1
    bars = pd.DataFrame(dict(open=prices, close=prices,
                             funding=np.where(idx.hour%8 == 0, .0001, np.nan)), index=idx)
    return bars.iloc[:-96], bars.iloc[-96:].copy()


def test_budget_costs_and_outer_isolation(sample):
    history, test = sample
    rows = []
    signal, selected = optimize.optimize(history, test, rows.append)
    json.dumps([rows, selected], allow_nan=False)
    assert [row["trial"] for row in rows] == list(range(1, 9))
    assert len({(tuple(r["factors"]), r["alpha"], r["threshold_bps"]) for r in rows}) == 8
    assert all(r["status"] == "ok" for r in rows)
    assert selected["score"] == max(r["score"] for r in rows)
    assert selected["formula"]["last_label"] == str(history.index[-25])
    assert not selected["deployable"]
    assert signal.isin([-1, 0, 1]).all() and signal.index.equals(test.index)
    assert any(f["metrics"]["transaction_costs"] > 0 for r in rows for f in r["folds"])
    for r in rows:
        for f in r["folds"]:
            assert pd.Timestamp(f["start"]) - pd.Timestamp(f["formula"]["last_label"]) == pd.Timedelta(hours=25)
    test.iloc[48:, :2] *= 1.15
    rerun = []
    changed, chosen = optimize.optimize(history, test, rerun.append)
    assert rows == rerun and selected == chosen
    pd.testing.assert_series_equal(signal[:48], changed[:48])


def test_failed_trials_are_not_dropped(sample, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("synthetic failure")
    monkeypatch.setattr(optimize, "run", fail)
    rows = []
    with pytest.raises(ValueError, match="no successful trials"):
        optimize.optimize(*sample, rows.append)
    assert len(rows) == 8
    assert all(r["status"] == "failed" and r["score"] is None for r in rows)


def test_no_search_when_registry_fails(sample):
    attempts = []

    def unavailable(row):
        attempts.append(row)
        raise OSError("unavailable")

    with pytest.raises(OSError):
        optimize.optimize(*sample, unavailable)
    assert len(attempts) == 1


def test_refuse_temporal_overlap(sample):
    history, test = sample
    with pytest.raises(ValueError, match="adjacent"):
        optimize.optimize(history, test.shift(-1, freq="h"), pytest.fail)
