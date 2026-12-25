import json

import pytest

from quant import research


def test_missing_data_records_failure_without_substitution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        research.batch("2025-01")
    root, = (tmp_path / "experiments").iterdir()
    assert json.loads((root / "failed.json").read_text()) == {
        "task": "BTCUSDT-1h", "error": "FileNotFoundError", "finished": 0}
    assert not (root / "complete.json").exists()


def test_cost_stress_is_linear():
    import pandas as pd
    from quant.engine import run

    index = pd.date_range("2025-01-01", periods=6, freq="1h", tz="UTC")
    bars = pd.DataFrame(dict(open=100., close=100., funding=.001), index=index)
    target = pd.Series([1, -1, 1, 1, 0, 0], index=index)
    base, _ = run(bars, target)
    stress, _ = run(bars, target, 10, 2, 4)
    assert stress.funding_cost.equals(base.funding_cost)
    assert stress.transaction_costs.equals(2 * base.transaction_costs)
    assert base.equity.iloc[-1] - stress.equity.iloc[-1] == pytest.approx(base.transaction_costs.sum())
