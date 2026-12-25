from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from quant import data


@pytest.fixture
def archives():
    times = pd.date_range("2025-01-01", periods=186, freq="4h", tz="UTC")
    ms = times.asi8 // 1_000_000
    bars = pd.DataFrame(dict(open_time=ms, open=10, high=12, low=9,
                             close=11, volume=100, close_time=ms + 14_399_999))
    rates = pd.DataFrame(dict(calc_time=ms[::2] + 15, funding_interval_hours=8,
                              last_funding_rate=0.0001))
    return bars, rates


@pytest.mark.parametrize("fault", ["missing", "duplicate", "close_time", "infinite",
                                   "price", "volume", "missing_rate", "invalid_rate"])
def test_invalid_input_rejected(archives, fault):
    bars, rates = archives
    if fault == "missing":
        bars = bars.iloc[1:]
    elif fault == "duplicate":
        bars.loc[1] = bars.loc[0]
    elif fault == "close_time":
        bars.loc[0, "close_time"] += 1
    elif fault == "infinite":
        bars["open"] = np.inf
    elif fault == "price":
        bars.loc[0, "high"] = 10
    elif fault == "volume":
        bars.loc[0, "volume"] = -1
    elif fault == "missing_rate":
        rates = rates.iloc[:-1]
    else:
        rates.loc[0, "last_funding_rate"] = np.nan
    with pytest.raises(ValueError):
        data._normalize(bars, rates, "4h", "2025-01")


def test_download_replay_and_integrity(tmp_path, monkeypatch, archives):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    payloads = {}
    for kind, frame in zip(["4h", "fundingRate"], archives):
        stream = BytesIO()
        frame.to_csv(stream, compression="zip", index=False)
        raw = stream.getvalue()
        name = f"BTCUSDT-{kind}-2025-01.zip"
        payloads[name] = raw
        payloads[name + ".CHECKSUM"] = f"{sha256(raw).hexdigest()}  {name}\n".encode()
    monkeypatch.setattr(data, "_read_url", lambda url: payloads[url.split("/")[-1]])
    key = "BTCUSDT", "4h", "2025-01"
    first = data.load(*key, fetch=True)
    assert first.funding.iloc[0] == 0.0001
    assert pd.isna(first.funding.iloc[1])
    payloads.clear()
    pd.testing.assert_frame_equal(first, data.load(*key))
    first.iloc[0, 0] += 1
    first.to_parquet(data.snapshot_path(*key))
    with pytest.raises(ValueError, match="Snapshot mismatch"):
        data.load(*key)
    (tmp_path / "raw" / "BTCUSDT-4h-2025-01.zip").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA256"):
        data.load(*key)
