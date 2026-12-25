"""Use synthetic hourly bars and a temporary private directory only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant import holdout


@pytest.fixture
def vault(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout, "ROOT", tmp_path)
    monkeypatch.setattr(holdout, "_authorize", lambda: None)
    index = pd.date_range("2025-06-01", periods=720, freq="1h", tz="UTC")
    price = np.linspace(100, 110, len(index))
    bars = pd.DataFrame(dict(open=price, high=price, low=price, close=price, volume=2.,
                             funding=np.where(index.hour % 8 == 0, .0001, np.nan)), index=index)
    raw = bars.to_parquet(engine="pyarrow")
    (tmp_path / "bars.parquet").write_bytes(raw)
    settings = dict(strategy="momentum", symbol="BTCUSDT", month="2025-06",
                    research_end="2025-05", digest=sha256(raw).hexdigest(),
                    min_excess=0., max_loss=.2)
    holdout.freeze(**settings)
    return tmp_path, settings


def test_denied_before_read(monkeypatch, tmp_path):
    monkeypatch.setattr(holdout, "ROOT", tmp_path)
    monkeypatch.setattr(holdout.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=2))
    with pytest.raises(PermissionError):
        holdout.consume()
    assert not list(tmp_path.iterdir())


def test_one_winner(vault):
    root, settings = vault
    with pytest.raises(FileExistsError):
        holdout.freeze(**settings)

    def attempt(_):
        try:
            holdout.consume()
            return True
        except (PermissionError, FileExistsError):
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(16))) == 1
    result = json.loads((root / "result.json").read_bytes())
    assert result["state"] == "finished" and result["deployable"] is False
    assert result["criteria_met"] is False
    assert "total_return" not in result


def test_research_overlap(vault):
    _, settings = vault
    for month in ("2025-01", "2025-04", "2025-05"):
        with pytest.raises(ValueError):
            holdout._plan(**{**settings, "month": month})


def test_code_pin(vault):
    root, _ = vault
    path = root / "freeze.json"
    plan = json.loads(path.read_bytes())
    plan["code"]["engine.py"] = "0" * 64
    path.write_text(json.dumps(plan))
    with pytest.raises(PermissionError):
        holdout.consume()
    assert not (root / "consumed.json").exists()


def test_corrupt_data_consumes_attempt(vault):
    root, _ = vault
    (root / "bars.parquet").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="changed"):
        holdout.consume()
    assert json.loads((root / "result.json").read_bytes())["state"] == "failed"
    with pytest.raises(PermissionError):
        holdout.consume()


def test_crash_after_claim(vault, monkeypatch):
    root, _ = vault

    def crash(plan):
        assert (root / "consumed.json").exists()
        raise SystemExit()

    monkeypatch.setattr(holdout, "_evaluate", crash)
    with pytest.raises(SystemExit):
        holdout.consume()
    with pytest.raises(FileExistsError):
        holdout.consume()
    assert not (root / "result.json").exists()
